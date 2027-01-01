#include "graph_compiler.h"
#include "data_input_shape.h"
#include "optimizer_parameter.h"
#include "tensor_index_select.h"
#include "dense_optimizer_node.h"
#include <cyxwiz/optimizers/optimizer_limits.h>
#include "attention_node_configuration.h"
#include <cyxwiz/attention_dimensions.h>
#include "graph_label_column.h"
#include "pins_compile.h"
#include "input_as_answer.h"
#include "loss_node_types.h"
#include "loss_ignore_index.h"
#include "matching_pairs.h"
#include "noise_removal.h"
#include "rl_graph_compile.h"
#include "column_list.h"
#include "column_role_exclusions.h"
#include "time_series_window_dimensions.h"
#include "fitted_state_link.h"
#include <tuple>
#include "normalize_from_training.h"
#include "normalize_statistics.h"
#include "sample_split.h"
#include "count_text.h"
#include "class_label_range.h"
#include "class_part_counts.h"
#include "role_transform.h"
#include "speaker_layers.h"
#include "classification_decision.h"
#include "loss_prediction_form.h"
#include "training_batcher_setup.h"
#include "text_token_metadata.h"
#include "sequence_fusion_presentation.h"
#include "quiet_build_log.h"
#include "training_randomness.h"
#include "error_codes.h"
#include "backend_placement_capabilities.h"
#include "execution_placement_plan.h"
#include "execution_device_preferences.h"
#include "provider_placement.h"
#include "extension_node_registry.h"
#include "guarded_extension_module.h"
#include "data_registry.h"
#include "dense_activation_configuration_policy.h"
#include "prelu_configuration.h"
#include "upsampling_configuration_policy.h"
#include "spatial_layer_shapes.h"
#include "spatial_sequential_head.h"
#include "audio_features.h"
#include "audio_clip_policy.h"
#include "audio_shortest_clip.h"
#include "audio_manifest.h"
#include "media_row_filter.h"
#include "paired_speech_text.h"
#include "sequence_length_parameter.h"
#include "sequence_length_readers.h"
#include "sequence_paths.h"
#include "sound_steps_compile.h"
#include "sequence_pool_layers.h"
#include "sequence_conv_section.h"
#include "arrow_dataset.h"
#include "held_training_input.h"
#include "parquet_backed_dataset.h"
#include "label_column_resolver.h"
#include "time_to_event_target.h"
#include "graph_topology_utils.h"
#include "training_input_graph.h"
#include "worker_defaults.h"
#include "node_metadata_registry.h"
#include "pipeline_runtime_capabilities.h"
#include "recurrent_configuration_policy.h"
#include "sequence_layer_dimensions.h"
#include "cyxwiz/recurrent_cuda_placement.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_node_factory.h"
#include "../gui/node_import_guardrails.h"
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <string_view>
#include <thread>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz {

void CompileImageSplit(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes);
void CompileAudioGroupedSplit(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes);
void CompileGroupedTable(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes);
void CheckImageClassesAgainstOutputs(TrainingConfiguration& config, const gui::MLNode& dataset_node);
void WarnEmbeddingBelowTokenizerCap(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                                    const std::unordered_set<int>& training_path_ids);

namespace {
// "28, 28, 1"
std::string ShapeListText(const std::vector<size_t>& shape) {
    std::string out;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(shape[i]);
    }
    return out;
}

// A padded target against what the loss's prediction gives (TOFIX251
// 251.14). Their steps vary per batch, so the loss checks those at run time;
// here the values of a step must be the target's, in its layout, or the
// prediction has exactly one more axis of size 1 (a Dense 1 head on the
// durations, ruling Q5). "" when they meet.
std::string PaddedTargetShapeRefusal(const std::string& head, std::vector<size_t> prediction, const std::string& part,
                                     const std::vector<size_t>& target) {
    if (prediction.empty() || target.empty()) return {};
    if (prediction.size() == target.size() + 1 && prediction.back() == 1) prediction.pop_back();
    const std::vector<size_t> predicted_step(prediction.begin() + 1, prediction.end());
    const std::vector<size_t> target_step(target.begin() + 1, target.end());
    if (predicted_step == target_step) return {};
    const auto values = [](const std::vector<size_t>& step) {
        size_t count = 1;
        for (const size_t size : step) count *= size;
        return count;
    };
    const size_t given = values(predicted_step);
    const size_t wanted = values(target_step);
    if (given != wanted) {
        const std::string unit = part == "audio" ? (wanted == 1 ? " bin" : " bins")
                                                 : (wanted == 1 ? " value a step" : " values a step");
        return "'" + head + "' gives " + std::to_string(given) + (given == 1 ? " value" : " values") +
               " a step, and the " + part + " target has " + std::to_string(wanted) + unit;
    }
    return "'" + head + "' gives each step as [" + ShapeListText(predicted_step) + "], and the " + part +
           " target as [" + ShapeListText(target_step) + "]: the loss compares them value by value";
}
}  // namespace

cyxwiz::image::ImageShape DecodedImageShape(const ImagePreprocessingConfig& image) {
    return {image.target_height > 0 ? static_cast<size_t>(image.target_height) : 224,
            image.target_width > 0 ? static_cast<size_t>(image.target_width) : 224, 3};
}
cyxwiz::image::ImageShape DecodedImageShape(const TrainingConfiguration& config) {
    return DecodedImageShape(config.image_preprocessing);
}

image::ImageShape PictureSteps::Shape() const { return CompiledImageShape(changes, cv_steps, DecodedImageShape(size)); }
std::vector<std::string> PictureSteps::ChannelNames() const {
    return CompiledImageChannels(changes, cv_steps, DecodedImageShape(size)).names;
}


namespace {
// Local helpers for issue collection. Kept in an anonymous namespace so
// they don't pollute the cyxwiz public surface.

void AddIssue(TrainingConfiguration& config, IssueLevel level,
              const std::string& message, int node_id = -1,
              const std::string& node_name = "",
              const std::string& error_code = "") {
    ValidationIssue issue;
    issue.level = level;
    issue.message = message;
    issue.node_id = node_id;
    issue.node_name = node_name;
    issue.error_code = error_code.empty()
        ? errors::Compiler::GenericIssue
        : error_code;
    config.issues.push_back(std::move(issue));
}

bool IsDatasetSourceType(gui::NodeType type) {
    return type == gui::NodeType::DataInput;
}

std::string DatasetRoleFromNode(const gui::MLNode& node) {
    auto it = node.parameters.find("dataset_role");
    return it == node.parameters.end() ? std::string{} : it->second;
}

const gui::MLNode* FindNodeById(
    const std::vector<gui::MLNode>& nodes,
    int node_id) {
    for (const auto& node : nodes) {
        if (node.id == node_id) return &node;
    }
    return nullptr;
}

const gui::NodePin* FindInputPinByName(
    const gui::MLNode& node,
    const std::string& pin_name) {
    for (const auto& pin : node.inputs) {
        if (pin.name == pin_name) return &pin;
    }
    return nullptr;
}

const gui::NodePin* FindPinById(
    const std::vector<gui::NodePin>& pins,
    int pin_id) {
    for (const auto& pin : pins) {
        if (pin.id == pin_id) return &pin;
    }
    return nullptr;
}

void CollectDatasetSourceOrigins(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    int node_id,
    int output_pin_id,
    std::unordered_set<int>& active_path,
    std::unordered_set<int>& origins,
    bool& invalid_path,
    bool& needs_pipeline_run) {
    const auto* node = FindNodeById(nodes, node_id);
    const auto* output_pin = node
        ? FindPinById(node->outputs, output_pin_id)
        : nullptr;
    if (!node || !output_pin || output_pin->type != gui::PinType::Dataset) {
        invalid_path = true;
        return;
    }

    if (IsDatasetSourceType(node->type)) {
        origins.insert(node->id);
        return;
    }

    // The Quality Analyzer, and a Row Filter over recordings or pictures, say
    // which files of the source train: the source stays the Data Input.
    const bool training_filter = node->type == gui::NodeType::QualityAnalyzer || ReadsMediaFiles(*node, nodes, links);
    const auto runtime_support = ResolvePipelineRuntimeSupport(node->type);
    const bool table_operator =
        runtime_support.mode == PipelineRuntimeSupportMode::OperatorBacked &&
        runtime_support.implementation_owner ==
            PipelineRuntimeImplementationOwner::PipelineOperatorFactory &&
        runtime_support.materializer_arrow_table_supported;
    // SQL, Text Clean, Filter Rows ... run in the pipeline run only: training
    // trains on that run's result (TOFIX178 S0-e).
    const bool run_step = !training_filter && IsPipelineRunTrainingStep(node->type);
    if (!training_filter && !table_operator && !run_step) {
        invalid_path = true;
        return;
    }
    if (run_step) needs_pipeline_run = true;

    if (!active_path.insert(node->id).second) {
        invalid_path = true;
        return;
    }

    bool found_dataset_input = false;
    for (const auto& link : links) {
        if (link.to_node != node->id) continue;
        const auto* input_pin = FindPinById(node->inputs, link.to_pin);
        if (!input_pin || input_pin->type != gui::PinType::Dataset) continue;
        found_dataset_input = true;
        CollectDatasetSourceOrigins(nodes, links, link.from_node, link.from_pin,
                                    active_path, origins, invalid_path, needs_pipeline_run);
    }
    if (!found_dataset_input) invalid_path = true;
    active_path.erase(node->id);
}

// A step that turns the Data Input's rows into the rows that train: a table
// operator (the Text Tokenizer, scalers, encoders) or a pipeline-run step (SQL,
// Row Filter). The Quality Analyzer, and a Row Filter over recordings or
// pictures, only leave files out.
bool IsTableDataStep(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                     const std::vector<gui::NodeLink>& links) {
    const gui::NodeType type = node.type;
    if (type == gui::NodeType::QualityAnalyzer || ReadsMediaFiles(node, nodes, links)) return false;
    const auto support = ResolvePipelineRuntimeSupport(type);
    const bool table_operator = support.mode == PipelineRuntimeSupportMode::OperatorBacked &&
                                support.implementation_owner ==
                                    PipelineRuntimeImplementationOwner::PipelineOperatorFactory &&
                                support.materializer_arrow_table_supported;
    return table_operator || IsPipelineRunTrainingStep(type);
}

// True when a data step reads the Data Input's dataset (through Dataset links)
// before training: what trains is its result, not the registered table
// (TOFIX242 2.7c: the compile reads the label of the registered table only when
// it is what trains, so it is never stricter than the run start).
bool DataStepReadsTheSource(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                            int data_node_id) {
    std::vector<int> frontier{data_node_id};
    std::unordered_set<int> seen{data_node_id};
    while (!frontier.empty()) {
        const int from = frontier.back();
        frontier.pop_back();
        const gui::MLNode* from_node = FindNodeById(nodes, from);
        if (!from_node) continue;
        for (const auto& link : links) {
            if (link.from_node != from || !seen.insert(link.to_node).second) continue;
            const auto* pin = FindPinById(from_node->outputs, link.from_pin);
            if (!pin || pin->type != gui::PinType::Dataset) continue;
            const gui::MLNode* to = FindNodeById(nodes, link.to_node);
            if (!to) continue;
            if (IsTableDataStep(*to, nodes, links)) return true;
            frontier.push_back(to->id);
        }
    }
    return false;
}

// The Row Filters between the Data Input's recordings or pictures and what
// reads them for training: the Data Split, or the Data Loader without one.
std::vector<const gui::MLNode*> FiltersOfTrainingFiles(const gui::MLNode* split, const std::vector<gui::MLNode>& nodes,
                                                       const std::vector<gui::NodeLink>& links,
                                                       const std::unordered_set<int>& data_path) {
    const gui::MLNode* reader =
        split ? split : FindFirstReachableNodeOfType(nodes, data_path, gui::NodeType::DataLoader);
    if (!reader) return {};
    for (const gui::NodePin& pin : reader->inputs) {
        if (pin.type != gui::PinType::Dataset || (split && pin.name != "Training Dataset")) continue;
        if (auto filters = MediaRowFiltersInto(*reader, pin.id, nodes, links); !filters.empty()) return filters;
    }
    return {};
}

const gui::MLNode* FindDatasetSourceConnectedToSplitInput(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const gui::MLNode& split_node,
    const std::string& pin_name,
    bool* has_connection = nullptr,
    bool* has_multiple_sources = nullptr,
    bool* needs_pipeline_run = nullptr) {
    if (has_connection) *has_connection = false;
    if (has_multiple_sources) *has_multiple_sources = false;
    if (needs_pipeline_run) *needs_pipeline_run = false;

    const auto* input_pin = FindInputPinByName(split_node, pin_name);
    if (!input_pin) return nullptr;

    std::unordered_set<int> origins;
    std::unordered_set<int> active_path;
    bool invalid_path = false;
    bool run_steps = false;
    for (const auto& link : links) {
        if (link.to_node != split_node.id || link.to_pin != input_pin->id) {
            continue;
        }
        if (has_connection) *has_connection = true;

        CollectDatasetSourceOrigins(nodes, links, link.from_node, link.from_pin,
                                    active_path, origins, invalid_path, run_steps);
    }
    if (needs_pipeline_run) *needs_pipeline_run = run_steps;
    if (origins.size() > 1) {
        if (has_multiple_sources) *has_multiple_sources = true;
        return nullptr;
    }
    if (invalid_path || origins.empty()) return nullptr;
    return FindNodeById(nodes, *origins.begin());
}

bool IsLossNode(const gui::MLNode& node);

bool SplitReachesLoss(
    const gui::MLNode& split_node,
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links) {
    const auto reachable = CollectReachableNodeIds(split_node.id, links);
    for (const auto& node : nodes) {
        if (IsLossNode(node) && reachable.count(node.id) > 0) {
            return true;
        }
    }
    return false;
}

}  // namespace

DatasetModality DatasetModalityFromNode(const gui::MLNode& node) {
    const auto category = node.parameters.find("file_category");
    if (category == node.parameters.end()) return DatasetModality::Unknown;
    if (category->second == "image") return DatasetModality::Image;
    if (category->second == "audio") return DatasetModality::Audio;
    if (category->second == "text") return DatasetModality::Text;
    if (category->second == "timeseries") return DatasetModality::TimeSeries;
    if (category->second == "paired_speech") return DatasetModality::PairedSpeech;
    if (category->second == "tabular") return DatasetModality::Tabular;
    return DatasetModality::Unknown;
}

namespace {

DatasetStorageKind DatasetStorageKindFromRegistry(
    const std::string& dataset_name) {
    if (dataset_name.empty()) return DatasetStorageKind::Unknown;
    // The Engine's dataset catalog decides; a Server Node job's catalog may not.
    if (auto kind = GraphDatasetStorageKind(dataset_name)) return *kind;
    if (GraphArrowDataset(dataset_name)) {
        return DatasetStorageKind::InMemoryArrow;
    }
    if (GraphParquetDataset(dataset_name)) {
        return DatasetStorageKind::DiskBackedParquet;
    }
    if (GraphDatasetIsKind(dataset_name, GraphDatasetKind::Sparse)) {
        return DatasetStorageKind::SparseFeatureCSR;
    }
    if (GraphDatasetIsKind(dataset_name, GraphDatasetKind::Image)) {
        return DatasetStorageKind::ImageCached;
    }
    if (GraphDatasetIsKind(dataset_name, GraphDatasetKind::Audio)) {
        return DatasetStorageKind::AudioCached;
    }
    if (GraphDatasetIsKind(dataset_name, GraphDatasetKind::Text)) {
        return DatasetStorageKind::TextCached;
    }
    return DatasetStorageKind::Unknown;
}

std::string FingerprintArrowSchema(
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& label_column,
    bool features_only) {
    if (!schema) return {};
    std::ostringstream identity;
    identity << (features_only ? "feature_schema.v1\n" : "schema.v1\n");
    for (const auto& field : schema->fields()) {
        if (features_only &&
            (field->name() == label_column ||
             field->name().rfind("__", 0) == 0)) {
            continue;
        }
        identity << field->name() << ':' << field->type()->ToString()
                 << ':' << (field->nullable() ? "nullable" : "required")
                 << '\n';
    }
    return StablePartitionFingerprint(identity.str());
}

std::string FingerprintFileIdentity(const std::string& source_path) {
    if (source_path.empty()) return {};
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path path(source_path);
    if (!fs::exists(path, ec) || ec) return {};
    const auto size = fs::is_regular_file(path, ec)
        ? static_cast<uintmax_t>(fs::file_size(path, ec))
        : uintmax_t{0};
    if (ec) return {};
    const auto modified = fs::last_write_time(path, ec);
    if (ec) return {};
    const auto modified_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        modified.time_since_epoch()).count();
    std::ostringstream identity;
    identity << "file_identity.v1\n"
             << fs::absolute(path, ec).lexically_normal().generic_string() << '\n'
             << size << '\n'
             << modified_ns << '\n';
    return ec ? std::string{} : StablePartitionFingerprint(identity.str());
}

void PopulateDatasetSourceProvenance(DatasetSourceRef& source) {
    if (!source.IsSupplied()) return;
    std::shared_ptr<arrow::Schema> schema;
    if (auto arrow_dataset = GraphArrowDataset(source.dataset_name)) {
        source.storage_kind = DatasetStorageKind::InMemoryArrow;
        source.row_count = arrow_dataset->GetNumRows();
        schema = arrow_dataset->GetSchema();
    } else if (auto parquet_dataset = GraphParquetDataset(source.dataset_name)) {
        source.storage_kind = DatasetStorageKind::DiskBackedParquet;
        source.row_count = parquet_dataset->GetNumRows();
        schema = parquet_dataset->GetSchema();
    } else if (GraphDatasetIsKind(source.dataset_name, GraphDatasetKind::Sparse)) {
        source.storage_kind = DatasetStorageKind::SparseFeatureCSR;
    }
    if (schema) {
        source.schema_fingerprint = FingerprintArrowSchema(
            schema, source.label_column, false);
        source.feature_schema_fingerprint = FingerprintArrowSchema(
            schema, source.label_column, true);
    }
    if (auto source_path = GraphDatasetSourcePath(source.dataset_name)) {
        source.source_fingerprint = FingerprintFileIdentity(*source_path);
    }
}

DatasetSourceRef DatasetSourceFromNode(
    const gui::MLNode& node,
    bool externally_supplied) {
    DatasetSourceRef source;
    source.dataset_name = DatasetNameFromNode(node);
    source.source_node_id = node.id;
    source.externally_supplied = externally_supplied;
    source.modality = DatasetModalityFromNode(node);
    source.storage_kind =
        DatasetStorageKindFromRegistry(source.dataset_name);
    return source;
}

void FinalizeResolvedPartitionContract(TrainingConfiguration& config) {
    auto& partitions = config.dataset_roles;
    PopulateDatasetSourceProvenance(partitions.train);
    PopulateDatasetSourceProvenance(partitions.dev);
    PopulateDatasetSourceProvenance(partitions.test);
    auto& policy = partitions.policy;
    policy.train_ratio = config.train_ratio;
    policy.dev_ratio = config.val_ratio;
    policy.test_ratio = config.test_ratio;
    policy.seed = config.split_seed;
    policy.stratified = config.stratified && !config.is_time_series && !policy.whole_classes;

    const bool all_roles_external =
        partitions.dev.IsSupplied() && partitions.test.IsSupplied();
    const bool parquet_stratified_fallback =
        policy.stratified &&
        partitions.train.storage_kind ==
            DatasetStorageKind::DiskBackedParquet;
    // policy.shuffle is the Data Split's own Shuffle as compiled (on without a
    // Data Split), and the one place the split builders read it from. It is
    // off where no row is drawn: every role supplied, or a time series (cut
    // in time order).
    if (all_roles_external) {
        policy.method = PartitionSplitMethod::None;
        policy.shuffle = false;
    } else if (parquet_stratified_fallback) {
        // Recorded as a random split for a training set kept on disk; the
        // split's Shuffle stays as set.
        policy.method = PartitionSplitMethod::Random;
        policy.stratified = false;
    } else if (config.is_time_series) {
        policy.method = PartitionSplitMethod::TimeOrdered;
        policy.shuffle = false;
    } else if (policy.stratified) {
        policy.method = PartitionSplitMethod::Stratified;
    } else {
        policy.method = PartitionSplitMethod::Random;
    }

    auto& manifest = partitions.manifest;
    manifest.train_origin = PartitionOrigin::External;
    manifest.dev_origin = partitions.dev.IsSupplied()
        ? PartitionOrigin::External
        : PartitionOrigin::Derived;
    manifest.test_origin = partitions.test.IsSupplied()
        ? PartitionOrigin::External
        : PartitionOrigin::Derived;
    manifest.dev_resolution_reason = partitions.dev.IsSupplied()
        ? "preserved in full from the connected Validation Dataset input"
        : "derived only from Training Dataset using Data Split policy";
    manifest.test_resolution_reason = partitions.test.IsSupplied()
        ? "preserved in full from the connected Test Dataset input"
        : "derived only from Training Dataset using Data Split policy";
    manifest.label_column = partitions.train.label_column;
    manifest.split_method = policy.method;
    manifest.train_ratio = config.train_ratio;
    manifest.dev_ratio = config.val_ratio;
    manifest.test_ratio = config.test_ratio;
    manifest.seed = config.split_seed;
    manifest.shuffle = policy.shuffle;
    manifest.stratified = policy.stratified;
    manifest.whole_classes = policy.whole_classes;
    manifest.training_source_fingerprint =
        partitions.train.source_fingerprint;
    manifest.validation_source_fingerprint = partitions.dev.IsSupplied()
        ? partitions.dev.source_fingerprint
        : partitions.train.source_fingerprint;
    manifest.test_source_fingerprint = partitions.test.IsSupplied()
        ? partitions.test.source_fingerprint
        : partitions.train.source_fingerprint;
    manifest.feature_schema_fingerprint =
        partitions.train.feature_schema_fingerprint;
    // An audio labels CSV with a group column: its groups stay whole, and the
    // split is not by class (TOFIX251 251.11; CompileAudioGroupedSplit).
    if (const auto clips = GraphAudioClipsOf(config.dataset_name); clips && clips->manifest)
        SetSplitGroupColumn(partitions, clips->manifest->group_column);

    const auto compatibility_with_train = [&](const DatasetSourceRef& role) {
        if (!role.IsSupplied()) return PartitionCompatibility::Compatible;
        if (partitions.train.schema_fingerprint.empty() ||
            role.schema_fingerprint.empty()) {
            return PartitionCompatibility::Unknown;
        }
        return partitions.train.schema_fingerprint == role.schema_fingerprint
            ? PartitionCompatibility::Compatible
            : PartitionCompatibility::Unknown;
    };
    manifest.dev_compatibility = compatibility_with_train(partitions.dev);
    manifest.test_compatibility = compatibility_with_train(partitions.test);

    int64_t compile_train_rows = -1;
    int64_t compile_dev_rows = partitions.dev.IsSupplied()
        ? partitions.dev.row_count : -1;
    int64_t compile_test_rows = partitions.test.IsSupplied()
        ? partitions.test.row_count : -1;
    if (partitions.train.row_count >= 0 &&
        policy.method != PartitionSplitMethod::Stratified) {
        const int64_t source_rows = partitions.train.row_count;
        compile_train_rows = static_cast<int64_t>(
            static_cast<double>(source_rows) * policy.train_ratio);
        int64_t derived_dev_rows = static_cast<int64_t>(
            static_cast<double>(source_rows) * policy.dev_ratio);
        int64_t derived_test_rows = std::max<int64_t>(
            0, source_rows - compile_train_rows - derived_dev_rows);
        if (!partitions.dev.IsSupplied()) compile_dev_rows = derived_dev_rows;
        if (!partitions.test.IsSupplied()) compile_test_rows = derived_test_rows;
    }
    FinalizePartitionManifest(
        partitions, compile_train_rows, compile_dev_rows, compile_test_rows);
}

bool IsOutputNodeType(gui::NodeType type) {
    return type == gui::NodeType::Output ||
           type == gui::NodeType::SequenceTagOutput;
}

bool IsPreTrainInspectionNode(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::DataProfiler:
        case gui::NodeType::DescribeStats:
        case gui::NodeType::CorrelationMatrix:
        case gui::NodeType::SampleRows:
        case gui::NodeType::ValueCounts:
        case gui::NodeType::DataValidator:
            return true;
        default:
            return false;
    }
}

bool HasReachablePreTrainInspectionNode(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& dataset_reachable) {
    for (const auto& node : nodes) {
        if (dataset_reachable.count(node.id) > 0 &&
            IsPreTrainInspectionNode(node.type)) {
            return true;
        }
    }
    return false;
}

size_t ParsePositiveSizeParam(const gui::MLNode& node,
                              const std::string& key,
                              size_t fallback) {
    auto it = node.parameters.find(key);
    if (it == node.parameters.end() || it->second.empty()) {
        return fallback;
    }
    try {
        long long parsed = std::stoll(it->second);
        return parsed > 0 ? static_cast<size_t>(parsed) : fallback;
    } catch (...) {
        return fallback;
    }
}

std::string FormatBytesForIssue(long double bytes) {
    constexpr long double kGiB =
        1024.0L * 1024.0L * 1024.0L;
    constexpr long double kMiB = 1024.0L * 1024.0L;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    if (bytes >= kGiB) {
        oss << static_cast<double>(bytes / kGiB) << " GiB";
    } else {
        oss << static_cast<double>(bytes / kMiB) << " MiB";
    }
    return oss.str();
}

std::string TextVectorizerName(gui::NodeType type) {
    if (type == gui::NodeType::CountVectorizer) {
        return "CountVectorizer";
    }
    return "TFIDFVectorizer";
}

bool IsSparseOutputValue(const std::map<std::string, std::string>& parameters) {
    auto output_format = parameters.find("output_format");
    if (output_format == parameters.end()) return false;
    std::string value = output_format->second;
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return value == "sparse";
}

void ValidateDenseTextVectorizerMaterializerMemory(
    TrainingConfiguration& config,
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& training_path_ids) {
    if (config.dataset_name.empty()) {
        return;
    }

    const gui::MLNode* vectorizer_node = nullptr;
    for (const auto& node : nodes) {
        if (training_path_ids.count(node.id) == 0) {
            continue;
        }
        if ((node.type == gui::NodeType::TFIDFVectorizer ||
             node.type == gui::NodeType::CountVectorizer) &&
            !IsSparseOutputValue(node.parameters)) {
            vectorizer_node = &node;
            break;
        }
    }
    if (!vectorizer_node) {
        return;
    }

    size_t sample_count = 0;
    if (const auto text_info = GraphTextDatasetInfoFor(config.dataset_name)) {
        sample_count = text_info->num_samples;
    }
    if (sample_count == 0) {
        if (auto arrow_ds = GraphArrowDataset(config.dataset_name)) {
            sample_count = static_cast<size_t>(arrow_ds->GetNumRows());
        } else if (auto pq_ds = GraphParquetDataset(config.dataset_name)) {
            sample_count = static_cast<size_t>(pq_ds->GetNumRows());
        }
    }
    if (sample_count == 0) {
        return;
    }

    const size_t max_features =
        ParsePositiveSizeParam(*vectorizer_node, "max_features", 2000);
    const std::string ngram_range =
        vectorizer_node->parameters.count("ngram_range")
            ? vectorizer_node->parameters.at("ngram_range")
            : "1,1";
    const std::string stop_words =
        vectorizer_node->parameters.count("stop_words")
            ? vectorizer_node->parameters.at("stop_words")
            : "english";
    constexpr long double kLargeBoundedOutputBytes =
        2.0L * 1024.0L * 1024.0L * 1024.0L;
    constexpr long double kElementBytes = 4.0L;
    const long double estimated_bytes =
        static_cast<long double>(sample_count) *
        static_cast<long double>(max_features) *
        kElementBytes;

    if (estimated_bytes <= kLargeBoundedOutputBytes) {
        return;
    }

    std::ostringstream msg;
    msg << TextVectorizerName(vectorizer_node->type)
        << " dense output is large: rows=" << sample_count
        << ", max_features=" << max_features
        << ", ngram_range=" << ngram_range
        << ", stop_words=" << stop_words
        << ", estimated Arrow feature allocation="
        << FormatBytesForIssue(estimated_bytes)
        << ". Dense text vectorizers are bounded by max_features, but this "
           "wide table may still pressure host memory before training starts. "
           "Lower max_features, use a sampled dataset, or wait for the sparse "
           "feature path before scaling this graph.";
    AddIssue(config, IssueLevel::Warning, msg.str(),
             vectorizer_node->id, vectorizer_node->name);
}

bool RequestsSparseFeatureOutput(const gui::MLNode& node) {
    if (node.type != gui::NodeType::CountVectorizer &&
        node.type != gui::NodeType::TFIDFVectorizer) {
        return false;
    }
    return IsSparseOutputValue(node.parameters);
}

bool IsTrainingModelLayerType(gui::NodeType type) {
    for (const auto& capability :
         GetPipelineSupportedTrainingRoleCapabilities()) {
        if (capability.node_type == type &&
            capability.role == PipelineTrainingSupportRole::ModelLayer) {
            return true;
        }
    }
    return ResolvePipelineTrainingBackendSupport(type).mode ==
           PipelineTrainingBackendSupportMode::UnsupportedSequentialModelLayer;
}

// True when sparse features reach training (one vectorizer's sparse output,
// not densified by a Truncated SVD).
bool ValidateSparseFeatureTrainingContract(
    TrainingConfiguration& config,
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& training_path_ids,
    const std::vector<int>& sorted_ids) {

    std::vector<const gui::MLNode*> sparse_vectorizers;
    for (int node_id : sorted_ids) {
        if (training_path_ids.count(node_id) == 0) continue;
        const auto* node = FindNodeById(nodes, node_id);
        if (!node || !RequestsSparseFeatureOutput(*node)) continue;
        // A Truncated SVD after it reads the sparse features and gives dense
        // columns (TOFIX129 D9): training then reads a table, not sparse batches.
        // Only when it reads the vectorizer's output itself, and every training
        // consumer of that output is one: anything between, or beside it, gets
        // the sparse columns.
        bool densified = false, other = false;
        for (const auto& link : links) {
            if (link.from_node != node->id || training_path_ids.count(link.to_node) == 0) continue;
            const auto* next = FindNodeById(nodes, link.to_node);
            if (next && next->type == gui::NodeType::TruncatedSVD) densified = true;
            else other = true;
        }
        densified = densified && !other;
        if (!densified) sparse_vectorizers.push_back(node);
    }
    if (sparse_vectorizers.empty()) return false;

    const auto* vectorizer = sparse_vectorizers.front();
    const size_t sparse_width = ParsePositiveSizeParam(
        *vectorizer, "max_features", 2000);
    config.text_preprocessing.max_length = static_cast<int>(sparse_width);
    config.input_size = sparse_width;
    config.input_shape = {sparse_width};
    if (sparse_vectorizers.size() > 1) {
        AddIssue(config, IssueLevel::Error,
                 "Sparse feature training supports exactly one reachable "
                 "CountVectorizer or TFIDFVectorizer on the selected path",
                 vectorizer->id, vectorizer->name,
                 errors::Compiler::UnsupportedTrainingNode);
    }

    if (config.sequence_batch.enabled || config.is_time_series) {
        AddIssue(config, IssueLevel::Error,
                 "Sparse feature training currently supports only non-sequence "
                 "tabular batches; sequence and time-series contracts require "
                 "a dedicated sparse batch shape owner",
                 vectorizer->id, vectorizer->name,
                 errors::Compiler::UnsupportedTrainingNode);
    }

    const auto downstream = CollectReachableNodeIds(vectorizer->id, links);
    const gui::MLNode* first_model_layer = nullptr;
    bool downstream_materializer_reported = false;
    for (int node_id : sorted_ids) {
        if (node_id == vectorizer->id ||
            training_path_ids.count(node_id) == 0 ||
            downstream.count(node_id) == 0) {
            continue;
        }
        const auto* node = FindNodeById(nodes, node_id);
        if (!node) continue;

        const auto runtime_support =
            ResolvePipelineRuntimeSupport(node->type);
        if (runtime_support.materializer_arrow_table_supported &&
            !downstream_materializer_reported) {
            AddIssue(config, IssueLevel::Error,
                     "Sparse output from node '" + vectorizer->name +
                         "' must be the final preprocessing output; downstream "
                         "operator '" + node->name + "' still requires an Arrow table",
                     node->id, node->name,
                     errors::Compiler::UnsupportedTrainingNode);
            downstream_materializer_reported = true;
        }
        if (!first_model_layer && IsTrainingModelLayerType(node->type)) {
            first_model_layer = node;
        }
    }

    if (!first_model_layer || first_model_layer->type != gui::NodeType::Dense) {
        const std::string actual = first_model_layer
            ? "'" + first_model_layer->name + "'"
            : "no reachable model layer";
        AddIssue(config, IssueLevel::Error,
                 "Sparse feature batches currently require Dense as the first "
                 "model layer; selected path has " + actual,
                 first_model_layer ? first_model_layer->id : vectorizer->id,
                 first_model_layer ? first_model_layer->name : vectorizer->name,
                 errors::Compiler::UnsupportedTrainingNode);
    }

    const DatasetSourceRef* external_roles[] = {
        &config.dataset_roles.dev, &config.dataset_roles.test};
    const char* role_names[] = {"Development", "Test"};
    for (size_t index = 0; index < 2; ++index) {
        const auto& role = *external_roles[index];
        if (!role.IsSupplied() ||
            role.storage_kind == DatasetStorageKind::Unknown ||
            role.storage_kind == DatasetStorageKind::SparseFeatureCSR) {
            continue;
        }
        AddIssue(config, IssueLevel::Error,
                 std::string(role_names[index]) +
                     " dataset must use SparseFeatureCSR when the selected "
                     "training path emits sparse features",
                 role.source_node_id, role.dataset_name,
                 errors::Compiler::UnsupportedTrainingNode);
    }
    return true;
}

// TextVocabulary and TextPadding linked from a tokenizer are legacy: their
// settings belong on the Text Tokenizer (ReportLegacyTextConfigNodes).
void ReportLegacyTextConfigNodes(TrainingConfiguration& config,
                                 const std::vector<gui::MLNode>& nodes,
                                 const std::vector<gui::NodeLink>& links) {
    for (const auto& link : links) {
        const auto* from = FindNodeById(nodes, link.from_node);
        const auto* to = FindNodeById(nodes, link.to_node);
        if (!from || !to || from->type != gui::NodeType::TextTokenizer) continue;
        if (to->type != gui::NodeType::TextVocabulary && to->type != gui::NodeType::TextPadding) continue;
        AddIssue(config, IssueLevel::Warning,
                 "'" + to->name + "' is a legacy node and its settings are not applied; set " +
                     (to->type == gui::NodeType::TextVocabulary ? "Min Word Freq and Max Vocab Size"
                                                                : "Max Length and Pad Value") +
                     " on '" + from->name + "' instead",
                 to->id, to->name);
    }
}

// Suggests sparse output for a wide dense vectorizer when the selected path
// meets every sparse training rule above (final preprocessing output,
// non-sequence, Dense first, no external dev/test roles). Sparse output keeps
// only the non-zero values, so preparation is faster and far smaller.
void SuggestSparseFeatureOutput(
    TrainingConfiguration& config,
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& training_path_ids,
    const std::vector<int>& sorted_ids) {
    constexpr size_t kSuggestSparseFromWidth = 1000;
    if (config.sequence_batch.enabled || config.is_time_series ||
        config.dataset_roles.dev.IsSupplied() ||
        config.dataset_roles.test.IsSupplied()) {
        return;
    }

    const gui::MLNode* vectorizer = nullptr;
    for (int node_id : sorted_ids) {
        if (training_path_ids.count(node_id) == 0) continue;
        const auto* node = FindNodeById(nodes, node_id);
        if (!node) continue;
        if (RequestsSparseFeatureOutput(*node)) return;  // already sparse
        if (node->type != gui::NodeType::TFIDFVectorizer &&
            node->type != gui::NodeType::CountVectorizer) {
            continue;
        }
        if (vectorizer) return;  // sparse supports exactly one vectorizer
        vectorizer = node;
    }
    if (!vectorizer) return;
    const size_t width = ParsePositiveSizeParam(*vectorizer, "max_features", 2000);
    if (width < kSuggestSparseFromWidth) return;

    const auto downstream = CollectReachableNodeIds(vectorizer->id, links);
    const gui::MLNode* first_model_layer = nullptr;
    for (int node_id : sorted_ids) {
        if (node_id == vectorizer->id || training_path_ids.count(node_id) == 0 ||
            downstream.count(node_id) == 0) {
            continue;
        }
        const auto* node = FindNodeById(nodes, node_id);
        if (!node) continue;
        if (ResolvePipelineRuntimeSupport(node->type).materializer_arrow_table_supported) {
            return;  // a later operator needs the dense Arrow table
        }
        if (!first_model_layer && IsTrainingModelLayerType(node->type)) {
            first_model_layer = node;
        }
    }
    if (!first_model_layer || first_model_layer->type != gui::NodeType::Dense) {
        return;
    }

    std::ostringstream message;
    message << "'" << vectorizer->name << "' outputs " << width
            << " dense feature columns (" << width * 4
            << " bytes per row) and most values are zero. Set its Output format "
               "to Sparse: data preparation is faster and uses far less memory; "
               "batches are made dense only when they reach the model.";
    AddIssue(config, IssueLevel::Warning, message.str(),
             vectorizer->id, vectorizer->name);
}

// A loss node from a plugin or a Python bundle (TOFIX125 P7). One that is
// not installed keeps the pins it was saved with: a Loss output says it was
// a loss, so the graph is refused for the missing node, not for "no loss".
bool IsExtensionLossNode(const gui::MLNode& node) {
    if (node.type != gui::NodeType::PluginCustom) return false;
    const auto descriptor = ExtensionNodeRegistry::Instance().Find(node.extension_type_id);
    if (descriptor) return descriptor->kind == ExtensionNodeKind::Loss;
    return std::any_of(node.outputs.begin(), node.outputs.end(),
                       [](const gui::NodePin& pin) { return pin.type == gui::PinType::Loss; });
}

// The graph's training objective: a built-in loss or an extension loss.
bool IsLossNode(const gui::MLNode& node) {
    return IsBuiltInLossNodeType(node.type) || IsExtensionLossNode(node);
}

// A node's category as the node registry has it (the node's own when the
// registry does not know its type).
gui::NodeCategory RegisteredCategory(const gui::MLNode& node) {
    auto& registry = NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(node.type);
    return metadata ? metadata->category : node.category;
}

GraphKinds KindsOf(std::function<bool(const gui::MLNode&)> model) {
    return {std::move(model), IsLossNode,
            [](const gui::MLNode& node) { return RegisteredCategory(node) == gui::NodeCategory::Training; }};
}

// The pins of every Data Loader that saves its list of them (TOFIX222).
std::unordered_set<int> SavedPinIds(const std::vector<gui::MLNode>& nodes) {
    std::unordered_set<int> ids;
    for (const auto& node : nodes)
        if (gui::HasSavedPins(node))
            for (const auto& pin : node.outputs) ids.insert(pin.id);
    return ids;
}

bool IsTrueParameter(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    if (it == node.parameters.end()) return false;
    std::string value = it->second;
    std::transform(
        value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value == "true" || value == "1" || value == "yes" ||
           value == "on";
}

TargetContract InferTargetContract(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& training_path_ids,
    const gui::MLNode* loss_node) {
    TargetContract contract;

    // Every currently executable tensor loss consumes an external target
    // stream. Future target-free estimator objectives should leave this false;
    // RL compilers should resolve Environment rather than a dataset label. A
    // loss that compares pairs reads which rows are the same, no label
    // (TOFIX222).
    contract.required_by_objective =
        loss_node && IsLossNode(*loss_node) && !LossComparesPairs(loss_node->type);

    for (const auto& node : nodes) {
        if (training_path_ids.count(node.id) == 0) continue;

        if (node.type == gui::NodeType::TimeSeriesWindow) {
            contract.origin = TargetOrigin::GraphGenerated;
            contract.value_kind = TargetValueKind::Continuous;
            contract.producer_node_id = node.id;
            contract.producer_node_name = node.name;
            contract.primary_column = "y";
            contract.width = ParsePositiveSizeParam(
                node, "label_width", 1);
            return contract;
        }

        // Causal language-model targets are shifted/generated from the input
        // token sequence. They are not a raw Data Input label column either.
        if (IsTrueParameter(node, "create_causal_lm_targets") ||
            IsTrueParameter(node, "sequence_create_causal_lm_targets")) {
            contract.origin = TargetOrigin::GraphGenerated;
            contract.value_kind = TargetValueKind::TokenIds;
            contract.producer_node_id = node.id;
            contract.producer_node_name = node.name;
            contract.primary_column = "target_ids";
            contract.width = 1;
            return contract;
        }
    }

    return contract;
}

const char* IssueLevelLabel(IssueLevel level) {
    switch (level) {
        case IssueLevel::Error:   return "ERROR";
        case IssueLevel::Warning: return "WARN";
        case IssueLevel::Info:    return "INFO";
    }
    return "?";
}

std::string ToLowerAscii(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
    return value;
}

std::string TrimAscii(std::string value) {
    auto is_space = [](unsigned char c) {
        return std::isspace(c) != 0;
    };
    value.erase(value.begin(),
                std::find_if(value.begin(), value.end(),
                             [&](char c) { return !is_space(static_cast<unsigned char>(c)); }));
    value.erase(std::find_if(value.rbegin(), value.rend(),
                             [&](char c) { return !is_space(static_cast<unsigned char>(c)); }).base(),
                value.end());
    return value;
}

bool IsTruthyParameterValue(const std::string& value) {
    const std::string lower = ToLowerAscii(value);
    return lower == "true" || lower == "1" || lower == "yes" ||
           lower == "on";
}

bool IsNeutralUnsupportedParameterValue(const std::string& key,
                                        const std::string& value) {
    const std::string lower = ToLowerAscii(value);
    return lower.empty() || lower == "false" || lower == "0" ||
           lower == "none" || lower == "off" ||
           (key == "balance_mode" && lower == "none") ||
           (key == "class_weight" && lower == "none");
}

std::vector<std::string> PresentUnsupportedParameters(
    const std::map<std::string, std::string>& parameters,
    const std::vector<const char*>& names,
    bool ignore_neutral_values = false) {
    std::vector<std::string> present;
    for (const char* name : names) {
        auto it = parameters.find(name);
        if (it == parameters.end()) {
            continue;
        }
        if (ignore_neutral_values &&
            IsNeutralUnsupportedParameterValue(name, it->second)) {
            continue;
        }
        present.push_back(name);
    }
    return present;
}

std::string JoinNames(const std::vector<std::string>& values) {
    std::ostringstream out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << values[i];
    }
    return out.str();
}

const std::string* FindParam(
    const std::map<std::string, std::string>& params,
    std::initializer_list<const char*> keys) {
    for (const char* key : keys) {
        auto it = params.find(key);
        if (it != params.end()) {
            return &it->second;
        }
    }
    return nullptr;
}

bool ParseFloatVectorLiteral(const std::string& raw,
                             std::vector<float>& values,
                             std::string& error) {
    std::string text = raw;
    for (char& c : text) {
        if (c == '[' || c == ']' || c == '(' || c == ')' ||
            c == ',' || c == ';') {
            c = ' ';
        }
    }

    values.clear();
    std::istringstream in(text);
    std::string token;
    while (in >> token) {
        try {
            size_t parsed = 0;
            const float weight = std::stof(token, &parsed);
            if (parsed != token.size() || !std::isfinite(weight) ||
                weight < 0.0f) {
                throw std::runtime_error("invalid weight");
            }
            values.push_back(weight);
        } catch (...) {
            error = "invalid float weight '" + token + "'";
            return false;
        }
    }
    return true;
}

void ValidateCrossEntropyWeightParams(
    TrainingConfiguration& config,
    const gui::MLNode& loss_node) {
    const auto& params = loss_node.parameters;
    const std::string* class_weight = FindParam(params, {"class_weight"});
    const std::string* explicit_weights =
        FindParam(params, {"class_weights", "weight", "weights"});

    if (class_weight && IsNeutralUnsupportedParameterValue(
            "class_weight", *class_weight)) {
        return;
    }

    const std::string* vector_source = explicit_weights;
    if (class_weight) {
        const std::string mode = ToLowerAscii(TrimAscii(*class_weight));
        if (mode == "balanced") {
            // Training resolves this from the Train part's class counts once
            // the batchers exist; a path that cannot count them stops the run
            // with the reason (never an unweighted fallback).
            return;
        }
        if (mode == "manual") {
            if (!explicit_weights ||
                IsNeutralUnsupportedParameterValue("class_weights",
                                                   *explicit_weights)) {
                AddIssue(
                    config,
                    IssueLevel::Error,
                    "CrossEntropy class_weight=manual requires class_weights.",
                    loss_node.id,
                    loss_node.name,
                    errors::Compiler::InvalidParameter);
                return;
            }
        } else if (!explicit_weights) {
            vector_source = class_weight;
        }
    }

    if (!vector_source ||
        IsNeutralUnsupportedParameterValue("class_weights", *vector_source)) {
        return;
    }

    std::vector<float> weights;
    std::string error;
    if (!ParseFloatVectorLiteral(*vector_source, weights, error)) {
        AddIssue(
            config,
            IssueLevel::Error,
            "CrossEntropy class_weights parse error: " + error,
            loss_node.id,
            loss_node.name,
            errors::Compiler::InvalidParameter);
        return;
    }

    const size_t expected_classes =
        config.preprocessing.num_classes > 0
            ? config.preprocessing.num_classes
            : config.output_size;
    if (expected_classes > 0 && weights.size() != expected_classes) {
        AddIssue(
            config,
            IssueLevel::Error,
            "CrossEntropy class_weights size (" +
                std::to_string(weights.size()) +
                ") does not match class/output count (" +
                std::to_string(expected_classes) + ")",
            loss_node.id,
            loss_node.name,
            errors::Compiler::LabelOutputShapeMismatch);
    }
}

// CrossEntropy and BCEWithLogits: label_smoothing in [0, 1).
void ValidateLabelSmoothing(
    TrainingConfiguration& config,
    const gui::MLNode& loss_node) {
    const std::string* raw =
        FindParam(loss_node.parameters, {"label_smoothing"});
    if (!raw || IsNeutralUnsupportedParameterValue("label_smoothing", *raw)) {
        return;
    }

    const std::string value = TrimAscii(*raw);
    try {
        size_t parsed = 0;
        const float smoothing = std::stof(value, &parsed);
        if (parsed != value.size() || !std::isfinite(smoothing) ||
            smoothing < 0.0f || smoothing >= 1.0f) {
            throw std::runtime_error("invalid label_smoothing");
        }
    } catch (...) {
        AddIssue(
            config,
            IssueLevel::Error,
            config.GetLossName() + " label_smoothing must be a finite float in [0, 1).",
            loss_node.id,
            loss_node.name,
            errors::Compiler::InvalidParameter);
    }
}

void ValidateBCEWithLogitsPosWeight(
    TrainingConfiguration& config,
    const gui::MLNode& loss_node) {
    const std::string* raw = FindParam(loss_node.parameters, {"pos_weight"});
    if (!raw || IsNeutralUnsupportedParameterValue("pos_weight", *raw)) {
        return;
    }

    const std::string value = TrimAscii(*raw);
    try {
        size_t parsed = 0;
        const float pos_weight = std::stof(value, &parsed);
        if (parsed != value.size() || !std::isfinite(pos_weight) ||
            pos_weight <= 0.0f) {
            throw std::runtime_error("invalid pos_weight");
        }
    } catch (...) {
        AddIssue(
            config,
            IssueLevel::Error,
            "BCEWithLogits pos_weight must be a positive finite float.",
            loss_node.id,
            loss_node.name,
            errors::Compiler::InvalidParameter);
    }
}

const char* ImplementationStatusLabel(NodeImplementationStatus status) {
    switch (status) {
        case NodeImplementationStatus::Implemented:
            return "implemented";
        case NodeImplementationStatus::Template:
            return "template/deferred";
        case NodeImplementationStatus::Deprecated:
            return "deprecated";
        case NodeImplementationStatus::External:
            return "external";
    }
    return "unknown";
}

const char* PreprocessingDomainLabel(PreprocessingDomain domain) {
    switch (domain) {
        case PreprocessingDomain::Tabular:    return "tabular";
        case PreprocessingDomain::Image:      return "image";
        case PreprocessingDomain::Audio:      return "audio";
        case PreprocessingDomain::Text:       return "text";
        case PreprocessingDomain::TimeSeries: return "time-series";
        case PreprocessingDomain::General:    return "general";
    }
    return "unknown";
}

bool IsGraphRuntimeMergeOp(gui::NodeType type) {
    return type == gui::NodeType::Add ||
           type == gui::NodeType::Multiply ||
           type == gui::NodeType::Average ||
           type == gui::NodeType::Concatenate;
}

bool IsGraphRuntimeBinaryMaskOp(gui::NodeType type) {
    return type == gui::NodeType::TensorCompare ||
           type == gui::NodeType::TensorLogicalMask;
}

bool IsGraphRuntimeLinalgOp(gui::NodeType type) {
    return type == gui::NodeType::TensorDot ||
           type == gui::NodeType::TensorBatchMatMul;
}

bool IsGraphRuntimeFanInOp(gui::NodeType type) {
    return IsGraphRuntimeMergeOp(type) ||
           IsGraphRuntimeBinaryMaskOp(type) ||
           IsGraphRuntimeLinalgOp(type);
}

bool HasParam(const std::map<std::string, std::string>& params,
              const char* key) {
    return params.find(key) != params.end();
}

std::string LowerParamValue(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value;
}

bool ParamIsEnabled(const std::map<std::string, std::string>& params,
                    const char* key) {
    auto it = params.find(key);
    if (it == params.end()) {
        return false;
    }

    std::string value = LowerParamValue(it->second);
    return value == "true" || value == "1" || value == "yes" ||
           value == "on";
}

bool LooksLikeSequenceBatchContract(const gui::MLNode& node,
                                    std::string& matched_key) {
    const auto& params = node.parameters;

    if (node.type == gui::NodeType::NERSequenceBuilder ||
        node.type == gui::NodeType::TokenVocabulary ||
        node.type == gui::NodeType::POSVocabulary ||
        node.type == gui::NodeType::NERTagVocabulary) {
        matched_key = "first_class_sequence_node";
        return true;
    }

    if (node.type == gui::NodeType::DataInput) {
        const char* category_keys[] = {
            "file_category",
            "dataset_category",
            "task_type"
        };

        for (const char* key : category_keys) {
            auto it = params.find(key);
            if (it == params.end()) {
                continue;
            }
            const std::string value = LowerParamValue(it->second);
            if (value == "sequence" || value == "sequence_text" ||
                value == "sequence_tagging" || value == "token_tagging" ||
                value == "ner") {
                matched_key = key;
                return true;
            }
        }

        const char* sequence_column_keys[] = {
            "token_column",
            "tokens_column",
            "token_sequence_column",
            "tag_column",
            "tags_column",
            "tag_sequence_column",
            "pos_column",
            "pos_sequence_column",
            "sentence_id_column",
            "sequence_id_column"
        };

        for (const char* key : sequence_column_keys) {
            if (HasParam(params, key)) {
                matched_key = key;
                return true;
            }
        }
    }

    if (node.type == gui::NodeType::DataLoader) {
        const char* sequence_loader_keys[] = {
            "batch_layout",
            "word_ids",
            "pos_ids",
            "tag_ids",
            "target_ids",
            "attention_mask",
            "sequence_lengths",
            "ignore_index",
            "target_ignore_index",
            "causal_lm_targets",
            "create_causal_lm_targets",
            "shifted_targets"
        };

        for (const char* key : sequence_loader_keys) {
            if (HasParam(params, key)) {
                matched_key = key;
                return true;
            }
        }
    }

    return false;
}

bool LooksLikeGenerativeTrainingSketch(const gui::MLNode& node,
                                       std::string& matched_key);

std::optional<int> ReadSequenceLength(const gui::MLNode& node, const char* key, int minimum = 0) {
    const auto it = node.parameters.find(key);
    if (it == node.parameters.end() || it->second.empty()) return std::nullopt;
    int value = 0;
    if (sequence_parameter::ParseInteger(it->second, value) && value >= minimum) return value;
    throw std::invalid_argument("'" + node.name + "': " + key + " must be an integer from " +
                                std::to_string(minimum) + " to 2147483647");
}

std::optional<int> DataInputSequenceLength(const gui::MLNode& node) {
    const auto length = ReadSequenceLength(node, "max_sequence_length");
    if (length.value_or(0) == 0) {
        if (const auto saved = ReadSequenceLength(node, "sequence_max_sequence_length")) return saved;
    }
    return length;
}

int TextTokenizerLength(const gui::MLNode& node) {
    const int length = ReadSequenceLength(node, "max_length", 1).value_or(sequence_parameter::kTokenizerLength);
    const auto label = node.parameters.find("label_col");
    if (!sequence_parameter::FitsArrowColumns(length, label != node.parameters.end() && !label->second.empty()))
        throw std::invalid_argument("'" + node.name + "': max_length plus label_col exceeds the Arrow column limit");
    return length;
}

void ExtractSequenceBatchContractFromNode(const gui::MLNode& node,
                                          SequenceBatchConfig& sequence) {
    const auto& params = node.parameters;
    if (node.type == gui::NodeType::NERSequenceBuilder || node.type == gui::NodeType::DataLoader) {
        const auto read_index = [&](const char* key, int& value) {
            const auto it = params.find(key);
            if (it != params.end())
                value = it->second.empty() ? -100 : ParseLossIgnoreIndex(it->second, key);
        };
        read_index("ignore_index", sequence.ignore_index);
        read_index("target_ignore_index", sequence.target_ignore_index);
    }

    if (node.type == gui::NodeType::DataInput) {
        auto copy_param = [&params](const char* from, std::string& to) {
            auto it = params.find(from);
            if (it != params.end() && !it->second.empty()) {
                to = it->second;
            }
        };

        std::string matched_key;
        if (LooksLikeSequenceBatchContract(node, matched_key)) {
            sequence.enabled = true;
        }

        copy_param("token_column", sequence.token_column);
        copy_param("tokens_column", sequence.token_column);
        copy_param("token_sequence_column", sequence.token_column);
        copy_param("pos_column", sequence.pos_column);
        copy_param("pos_sequence_column", sequence.pos_column);
        copy_param("tag_column", sequence.tag_column);
        copy_param("tags_column", sequence.tag_column);
        copy_param("tag_sequence_column", sequence.tag_column);
        copy_param("target_column", sequence.target_column);
        copy_param("target_ids_column", sequence.target_column);
        copy_param("decoder_target_column", sequence.target_column);
        copy_param("sentence_id_column", sequence.sentence_id_column);
        copy_param("sequence_id_column", sequence.sentence_id_column);

        // A sequence Data Input carries the whole token-tagging contract
        // (TOFIX112): the training graph is Data Input -> Split -> DataLoader.
        if (const auto length = DataInputSequenceLength(node)) sequence.max_sequence_length = *length;
        std::string generative_key;
        if (LooksLikeGenerativeTrainingSketch(node, generative_key)) {
            sequence.enabled = true;
            sequence.create_causal_lm_targets = true;
        }
    }

    if (node.type == gui::NodeType::NERSequenceBuilder) {
        sequence.enabled = true;
        auto copy_param = [&params](const char* from, std::string& to) {
            auto it = params.find(from);
            if (it != params.end() && !it->second.empty()) {
                to = it->second;
            }
        };

        copy_param("token_column", sequence.token_column);
        copy_param("tokens_column", sequence.token_column);
        copy_param("token_sequence_column", sequence.token_column);
        copy_param("pos_column", sequence.pos_column);
        copy_param("pos_sequence_column", sequence.pos_column);
        copy_param("tag_column", sequence.tag_column);
        copy_param("tags_column", sequence.tag_column);
        copy_param("tag_sequence_column", sequence.tag_column);
        copy_param("target_column", sequence.target_column);
        copy_param("target_ids_column", sequence.target_column);
        copy_param("decoder_target_column", sequence.target_column);
        copy_param("sentence_id_column", sequence.sentence_id_column);
        copy_param("sequence_id_column", sequence.sentence_id_column);

        if (params.count("max_sequence_length"))
            sequence.max_sequence_length = ReadSequenceLength(node, "max_sequence_length").value_or(0);
    }

    if (node.type == gui::NodeType::DataLoader) {
        std::string matched_key;
        if (LooksLikeSequenceBatchContract(node, matched_key)) {
            sequence.enabled = true;
        }

        auto layout_it = params.find("batch_layout");
        if (layout_it != params.end()) {
            sequence.batch_first = LowerParamValue(layout_it->second) != "time_first";
        }

        auto causal_it = params.find("create_causal_lm_targets");
        if (causal_it == params.end()) {
            causal_it = params.find("causal_lm_targets");
        }
        if (causal_it != params.end()) {
            const std::string value = LowerParamValue(causal_it->second);
            sequence.create_causal_lm_targets =
                value != "false" && value != "0" && value != "off";
        }
        if (HasParam(params, "target_ids") || HasParam(params, "shifted_targets")) {
            sequence.create_causal_lm_targets = true;
        }

        const char* key = params.count("max_sequence_length") ? "max_sequence_length" : "sequence_length";
        if (params.count(key)) sequence.max_sequence_length = ReadSequenceLength(node, key).value_or(0);
    }

    if (node.type == gui::NodeType::TextPadding) {
        if (params.count("max_length")) {
            if (const auto length = ReadSequenceLength(node, "max_length", 1)) sequence.max_sequence_length = *length;
        } else if (const auto length = ReadSequenceLength(node, "max_sequence_length")) {
            sequence.max_sequence_length = *length;
        }
    }

}

void ExtractSequenceBatchContract(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& training_path_ids,
    TrainingConfiguration& config) {
    if (training_path_ids.empty()) {
        return;
    }

    const auto extract = [&](const gui::MLNode& node) {
        try {
            ExtractSequenceBatchContractFromNode(node, config.sequence_batch);
        } catch (const std::invalid_argument& error) {
            AddIssue(config, IssueLevel::Error, error.what(), node.id, node.name, errors::Compiler::InvalidParameter);
        }
    };
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::TextPadding && training_path_ids.count(node.id)) extract(node);
    }
    // A padding override applies last, only on the path to the loss. An
    // unrelated padding node must neither resize nor reject this batch.
    for (const auto& node : nodes) {
        if (node.type == gui::NodeType::TextPadding && training_path_ids.count(node.id)) extract(node);
    }
}

bool LooksLikeGenerativeTrainingSketch(const gui::MLNode& node,
                                       std::string& matched_key) {
    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "causal",
        "causal_mask",
        "autoregressive",
        "decoder_only",
        "generation",
        "generate",
        "language_model",
        "causal_lm",
        "teacher_forcing"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    const char* design_keys[] = {
        "shifted_targets",
        "shift_targets",
        "target_shift",
        "next_token_target",
        "prompt_column",
        "completion_column",
        "decoder_target_column"
    };

    for (const char* key : design_keys) {
        if (HasParam(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

bool LooksLikeImportedFineTuningSketch(const gui::MLNode& node,
                                       std::string& matched_key) {
    if (node.type == gui::NodeType::DNNModelLoad ||
        node.type == gui::NodeType::PretrainedYOLO ||
        node.type == gui::NodeType::PretrainedMobileNet ||
        node.type == gui::NodeType::PretrainedOpenPose ||
        node.type == gui::NodeType::PretrainedFaceNet) {
        matched_key = "pretrained model node";
        return true;
    }

    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "pretrained",
        "fine_tune",
        "fine_tuning",
        "transfer_learning",
        "enable_transfer_learning",
        "load_optimizer_state",
        "allow_shape_mismatch",
        "freeze",
        "freeze_layers",
        "unfreeze_layers",
        "lora"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    const char* design_keys[] = {
        "pretrained_model",
        "pretrained_model_path",
        "pretrained_checkpoint",
        "checkpoint_path",
        "weights_path",
        "model_path",
        "base_model",
        "adapter_path",
        "import_format",
        "onnx_path",
        "safetensors_path",
        "gguf_path",
        "freeze_mode",
        "unfreeze_last_n",
        "frozen_layers",
        "trainable_layers"
    };

    for (const char* key : design_keys) {
        if (HasParam(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

bool LooksLikeDetectionSegmentationTrainingSketch(const gui::MLNode& node,
                                                  std::string& matched_key) {
    if (node.type == gui::NodeType::DNNDetect ||
        node.type == gui::NodeType::DNNPoseEstimate ||
        node.type == gui::NodeType::DNNFaceDetect ||
        node.type == gui::NodeType::PretrainedYOLO ||
        node.type == gui::NodeType::PretrainedOpenPose ||
        node.type == gui::NodeType::PretrainedFaceNet ||
        node.type == gui::NodeType::NonMaxSuppression ||
        node.type == gui::NodeType::ThresholdFilter) {
        matched_key = "detection node";
        return true;
    }

    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "object_detection",
        "detection_training",
        "instance_segmentation",
        "semantic_segmentation",
        "segmentation_training",
        "mask_training",
        "yolo_training",
        "pose_estimation"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    const char* design_keys[] = {
        "bbox_column",
        "bboxes_column",
        "boxes_column",
        "box_target_column",
        "mask_column",
        "masks_column",
        "segmentation_mask_column",
        "class_target_column",
        "object_id_column",
        "image_id_column",
        "area_column",
        "iscrowd_column",
        "anchor_boxes",
        "anchors",
        "nms_threshold",
        "iou_threshold",
        "map_metric"
    };

    for (const char* key : design_keys) {
        if (HasParam(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

bool LooksLikeTimeDistributedTrainingSketch(const gui::MLNode& node,
                                            std::string& matched_key) {
    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "time_distributed",
        "per_timestep",
        "per_token_head"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

// Settings that ask for a training step no step of the Engine reads: the run
// would go on as if they were not there.
bool AsksForUnreadTrainingStep(const gui::MLNode& node, std::string& matched_key) {
    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "vae_training",
        "gan_training",
        "diffusion_training"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    const char* design_keys[] = {
        "latent_mean",
        "latent_logvar",
        "logvar",
        "kl_loss_weight",
        "beta_vae",
        "generator_loss",
        "discriminator_loss",
        "gradient_penalty",
        "noise_scheduler",
        "diffusion_scheduler",
        "diffusion_timestep",
        "timestep_embedding",
        "noise_prediction_target"
    };

    for (const char* key : design_keys) {
        if (HasParam(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

bool LooksLikeMetricLearningTrainingSketch(const gui::MLNode& node,
                                           std::string& matched_key) {
    switch (node.type) {
        // These train or measure (ExtractMetricSamplingConfiguration,
        // ExtractMetricEvaluationConfiguration).
        case gui::NodeType::PairMetrics:
        case gui::NodeType::RetrievalMetrics:
        case gui::NodeType::EmbeddingOutput:
        case gui::NodeType::PairScoreOutput:
        case gui::NodeType::PairDatasetBuilder:
        case gui::NodeType::TripletDatasetBuilder:
        case gui::NodeType::ContrastiveLoss:
        case gui::NodeType::CosineEmbeddingLoss:
        case gui::NodeType::TripletLoss:
            return false;
        default:
            break;
    }

    const char* sketch_names[] = {
        "PairDatasetBuilder",
        "TripletDatasetBuilder",
        "ContrastiveLoss",
        "CosineEmbeddingLoss",
        "TripletLoss",
        "PairMetrics",
        "RetrievalMetrics",
        "EmbeddingOutput",
        "PairScoreOutput"
    };

    for (const char* name : sketch_names) {
        if (node.name == name) {
            matched_key = name;
            return true;
        }
    }

    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "metric_learning"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    const char* design_keys[] = {
        "anchor_column",
        "positive_column",
        "negative_column",
        "sample_a_column",
        "sample_b_column",
        "pair_label_column",
        "triplet_id_column",
        "pair_id_column"
    };

    for (const char* key : design_keys) {
        if (HasParam(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

bool LooksLikeGNNTrainingSketch(const gui::MLNode& node,
                                std::string& matched_key) {
    const char* sketch_names[] = {
        "GraphConv",
        "GraphConvolution",
        "GCNConv",
        "GATConv",
        "GraphSAGEConv",
        "SAGEConv",
        "GINConv",
        "MessagePassing",
        "GNNLayer",
        "GraphReadout",
        "GraphPooling"
    };

    for (const char* name : sketch_names) {
        if (node.name == name) {
            matched_key = name;
            return true;
        }
    }

    const auto& params = node.parameters;
    const char* enabled_keys[] = {
        "gnn_training",
        "graph_neural_network",
        "message_passing",
        "node_classification",
        "link_prediction",
        "graph_classification"
    };

    for (const char* key : enabled_keys) {
        if (ParamIsEnabled(params, key)) {
            matched_key = key;
            return true;
        }
    }

    const char* design_keys[] = {
        "edge_index",
        "edge_index_column",
        "edge_attr",
        "edge_attr_column",
        "node_feature_column",
        "node_features_column",
        "adjacency_matrix_column"
    };

    for (const char* key : design_keys) {
        if (HasParam(params, key)) {
            matched_key = key;
            return true;
        }
    }

    return false;
}

bool IsTensorInputPin(const gui::MLNode& node, int pin_id) {
    for (const auto& pin : node.inputs) {
        if (pin.id == pin_id) {
            return pin.is_input && pin.type == gui::PinType::Tensor;
        }
    }
    return false;
}

int CountConnectedSelectedTensorInputs(
    const gui::MLNode& node,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& selected_node_ids) {
    int connected = 0;
    for (const auto& link : links) {
        if (link.to_node != node.id) {
            continue;
        }
        if (selected_node_ids.count(link.from_node) == 0 ||
            selected_node_ids.count(link.to_node) == 0) {
            continue;
        }
        if (IsTensorInputPin(node, link.to_pin)) {
            ++connected;
        }
    }
    return connected;
}

bool HasConnectedSelectedInputPinNamed(
    const gui::MLNode& node,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& selected_node_ids,
    const char* pin_name) {
    for (const auto& pin : node.inputs) {
        if (!pin.is_input || pin.name != pin_name) {
            continue;
        }
        for (const auto& link : links) {
            if (link.to_node == node.id &&
                link.to_pin == pin.id &&
                selected_node_ids.count(link.from_node) > 0 &&
                selected_node_ids.count(link.to_node) > 0) {
                return true;
            }
        }
    }
    return false;
}

bool HasConnectedSelectedOutputPinNamed(
    const gui::MLNode& node,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& selected_node_ids,
    const char* pin_name) {
    for (const auto& pin : node.outputs) {
        if (pin.is_input || pin.name != pin_name) {
            continue;
        }
        for (const auto& link : links) {
            if (link.from_node == node.id &&
                link.from_pin == pin.id &&
                selected_node_ids.count(link.from_node) > 0 &&
                selected_node_ids.count(link.to_node) > 0) {
                return true;
            }
        }
    }
    return false;
}

// Build the legacy single-string error_message from the issues list so
// existing callers that only look at error_message keep working.
std::string JoinErrorMessages(const std::vector<ValidationIssue>& issues) {
    std::ostringstream out;
    bool first = true;
    for (const auto& i : issues) {
        if (i.level != IssueLevel::Error) continue;
        if (!first) out << "; ";
        first = false;
        if (!i.node_name.empty()) {
            out << "[" << i.node_name << "] ";
        }
        if (!i.error_code.empty()) {
            out << "[" << i.error_code << "] ";
        }
        out << i.message;
    }
    return out.str();
}

// An image Data Input feeds [H, W, C] samples: the Resize node's target (or
// the batcher's 224x224 default) with three channels, then the shape the image
// transforms leave (crops, Grayscale). The image batcher uses the same plan,
// so the As compiled card's shapes are the training shapes (TOFIX140 A1).
void ApplyImageInputShape(TrainingConfiguration& config) {
    if (config.preprocessing_domain != PreprocessingDomain::Image) {
        return;
    }
    const auto shape =
        cyxwiz::CompiledImageShape(config.image_augmentation, config.image_cv_steps, DecodedImageShape(config));
    config.input_shape = {shape.height, shape.width, shape.channels};
    config.input_size = shape.Size();
    config.image_channels =
        cyxwiz::CompiledImageChannels(config.image_augmentation, config.image_cv_steps, DecodedImageShape(config));
}

// A model read back for use or export whose recordings are not loaded: the
// values of a frame follow from the feature node's settings (the raw waveform:
// one a sample), so the layers' widths do too. How many frames a clip has does
// not: [0, values], where 0 is a size that is not known.
void ApplyAudioStepWidth(GraphCompiler::Purpose purpose, TrainingConfiguration& config) {
    if (purpose == GraphCompiler::Purpose::Training || !config.input_shape.empty()) return;
    const AudioPreprocessingConfig& sound = config.audio_preprocessing;
    config.input_shape = {0, sound.has_feature_node ? AudioFeatureBins(sound) : 1};
}

// An audio Data Input feeds [frames, bins] samples: what `node` (the feature
// node) gives for clips of the loaded set's length and rate. The frames are not
// known until the set is loaded (ApplyAudioStepWidth).
void ApplyAudioFeatureShape(const gui::MLNode& node, GraphCompiler::Purpose purpose, TrainingConfiguration& config) {
    if (config.preprocessing_domain != PreprocessingDomain::Audio ||
        config.audio_preprocessing.feature_node_id != node.id)
        return;
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    if (!clips) return ApplyAudioStepWidth(purpose, config);
    config.audio_preprocessing.clip_mode = clips->clip_mode;
    const AudioFeatureShape shape = AudioFeatureShapeOf(config.audio_preprocessing, clips->sample_rate, clips->samples);
    if (shape.error.empty()) {
        ApplyAudioInputShape(shape, config);
        if (const std::string warning = EmptyMelBandsWarning(config.audio_preprocessing, clips->sample_rate); !warning.empty())
            AddIssue(config, IssueLevel::Warning, warning, node.id, node.name, errors::Compiler::InvalidParameter);
    } else {
        AddIssue(config, IssueLevel::Error, "'" + node.name + "' gives no features: " + shape.error, node.id, node.name,
                 errors::Compiler::InvalidParameter);
    }
}

// The model's steps in words: a clip's frames (a feature node) or its samples
// (the raw waveform).
const char* AudioStepsWord(const TrainingConfiguration& config) {
    return config.audio_preprocessing.has_feature_node ? "frames" : "samples";
}

// Whole clip mode: each batch has the frames of its longest clip, and each
// clip's own frames end at its length. Along the layers that keep the frames
// (sequence_length_readers.h) the recurrent and attention layers, Conv1D and
// Max / Avg Pool 1D read the lengths; the first layer that ends or changes the
// frames decides: LSTM, GRU and RNN end them at each clip's last real frame,
// and Global Avg / Max Pool pools each clip's own frames (sequence_pool_layers.h);
// Adaptive Avg Pool reads the padding as silence (a warning); a layer whose
// size follows the number of frames (Flatten, Reshape, Conv2D ...) cannot
// take batches of different lengths (an error).
// A paired speech set has no clip mode to choose (TOFIX251 251.13): its
// batches are always as long as their longest recording, so its words name
// no clip mode.
void CheckWholeClipLayers(TrainingConfiguration& config, const std::vector<size_t>& features, bool branched,
                          bool paired) {
    const std::string steps = AudioStepsWord(config);
    const std::string clip = paired ? "recording" : "clip";
    // A branched graph: the layers that read the features themselves, and
    // those that end the steps another layer made of them.
    const SequencePaths paths = ResolveSequencePaths(config);
    const CompiledFieldPin* sound = config.SoundField();
    const int audio = sound ? sound->pin_id : SequencePath::kModelInput;
    const auto ends_steps = [&](size_t index) {
        const auto out = paths.outputs.find(config.layers[index].node_id);
        return paths.inputs[index].steps && paths.inputs[index].origin == audio &&
               (out == paths.outputs.end() || !out->second.origin);
    };
    for (size_t index = 0; index < config.layers.size(); ++index) {
        const auto& layer = config.layers[index];
        if (branched && layer.input_shape != features && !ends_steps(index)) continue;
        if (KeepsSequenceAxis(config, index)) continue;
        switch (layer.type) {
            case gui::NodeType::LSTM:
            case gui::NodeType::GRU:
            case gui::NodeType::RNN:
            // Each clip's own frames, from its sound's length (251.21d).
            case gui::NodeType::ApplyMask:
            case gui::NodeType::AttentivePool:
                break;
            case gui::NodeType::GlobalAvgPool:
            case gui::NodeType::GlobalMaxPool:
                if (BuildsSequencePoolModule(config, index)) break;
                [[fallthrough]];
            case gui::NodeType::AdaptiveAvgPool:
                AddIssue(config, IssueLevel::Warning,
                         "'" + layer.name + "' reads the padding after each shorter " + clip + " as " + steps +
                             " of silence (zeros): " +
                             (paired ? "in a paired speech batch" : "with Whole clip on the Data Input") + ", only " +
                             kWholeClipLengthReaders + " on the " + steps + " skip it",
                         layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
                break;
            default:
                AddIssue(config, IssueLevel::Error,
                         "'" + layer.name + "' needs every " + clip + " to have the same number of " + steps + ", and " +
                             (paired ? std::string("a paired speech batch is as long as its longest recording: end the ")
                                     : "Whole clip on the Data Input gives each batch the length of its longest clip: "
                                       "choose Head, Centre or Random there, or end the ") +
                             steps + " first with an LSTM, GRU or RNN (return sequences off), a Global Avg / Max Pool or an Attentive Pool",
                         layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
                break;
        }
        if (!branched) return;
    }
}

// Layer `node_id` of a graph that branches reads the data itself, through
// data steps and Identity only: marks its edge so it gets the data's rows as
// the steps `sample`, [L, C] (CompiledGraphEdge::rows_as_steps). False, and
// nothing is marked, for a layer fed by another layer or a merge, for a source
// with named parts, and for rows that do not hold that many values.
bool ReadDataRowsAsSteps(TrainingConfiguration& config, int node_id, const std::vector<size_t>& sample) {
    if (config.HasFields() || sample.size() != 2 || config.input_shape.size() != 1 || sample[0] == 0 ||
        sample[1] == 0 || sample[0] * sample[1] != config.input_shape[0])
        return false;
    auto& edges = config.graph_plan.edges;
    const auto edge_into = [&edges](int id) {
        return std::find_if(edges.begin(), edges.end(), [id](const CompiledGraphEdge& e) { return e.to_node_id == id; });
    };
    const auto into = edge_into(node_id);
    for (auto edge = into; edge != edges.end(); edge = edge_into(edge->from_node_id)) {
        const int from = edge->from_node_id;
        if (from == config.graph_plan.data_node_id) {
            into->rows_as_steps = sample;
            return true;
        }
        const auto& ops = config.graph_op_node_ids;
        if (std::find(ops.begin(), ops.end(), from) != ops.end() ||
            std::any_of(config.layers.begin(), config.layers.end(),
                        [from](const CompiledLayer& layer) { return layer.node_id == from; }))
            return false;
    }
    return false;
}

// Whole clip mode with 1-D windows on the clips (audio_shortest_clip.h):
// the shortest recording of the training dataset and of each dataset wired to
// the Data Split must keep a step through every window; refused on the first
// layer that leaves one of them none, naming the dataset and its part. A
// wired dataset not loaded yet is checked when the run reads it.
void CheckShortestClipSteps(TrainingConfiguration& config) {
    const auto check = [&](const std::string& name, const std::string& part) {
        const auto clips = GraphAudioClipsOf(name);
        if (!clips || clips->clip_mode != AudioClipMode::Whole) return;
        const auto refusal = RefuseShortestClip(config, {clips->sample_rate, clips->shortest, clips->samples},
                                                "'" + name + "' (" + part + ")");
        if (!refusal) return;
        const CompiledLayer& layer = config.layers[refusal->layer];
        AddIssue(config, IssueLevel::Error, refusal->message, layer.node_id, layer.name,
                 errors::Compiler::TensorShapeMismatch);
    };
    check(config.dataset_name, "the training dataset");
    for (const auto& [role, part] : {std::pair{&config.dataset_roles.dev, "wired as validation"},
                                     std::pair{&config.dataset_roles.test, "wired as test"}})
        if (role->IsSupplied() && !role->joined_to_training) check(role->dataset_name, part);
    for (const auto& [pin, sounds] : config.loader_pins.sounds) {
        const AudioPreprocessingConfig& features = sounds.features;
        const auto refusal = RefuseShortestClip(config, {features.spec.sample_rate, sounds.shortest, features.clip_samples}, "the pin '" + pin + "'", pin);
        if (!refusal) continue;
        const CompiledLayer& layer = config.layers[refusal->layer];
        AddIssue(config, IssueLevel::Error, refusal->message, layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
    }
}

// Audio features are [frames, bins] samples, the raw waveform [samples, 1]. A
// Dense or a Batch Norm reads a sample as one row of values, so the first one
// needs a Flatten before it; on the raw waveform the first is refused on the
// Data Input with CW-C-0205, whose quick fix adds a feature node after it.
void CheckAudioInputLayers(TrainingConfiguration& config, const gui::MLNode* dataset_node) {
    // A paired speech model that does not read the audio has no layer that
    // reads its features (its feature node gives only the frames).
    if (config.HasFields() && std::none_of(config.fields.begin(), config.fields.end(), [](const CompiledFieldPin& f) {
            return f.name == "audio" && f.role != FieldRole::Unwired;
        }))
        return;
    const bool waveform = !config.audio_preprocessing.has_feature_node;
    const bool branched = config.RunsOnGraphRuntime();
    const std::vector<size_t> features = ReadsFrameSequences(config) ? config.input_shape : std::vector<size_t>{};
    const SequencePaths paths = ResolveSequencePaths(config);
    bool first = true;  // only activations and Dropout so far
    for (size_t index = 0; index < config.layers.size(); ++index) {
        const auto& layer = config.layers[index];
        const bool reads_features = first || (branched && !features.empty() && layer.input_shape == features);
        if (!spatial::IsShapePreservingLayer(layer.type)) first = false;
        // A Conv1D's steps can have the features' shape and are not the features.
        if (!reads_features || paths.inputs[index].conv_steps) continue;
        if ((layer.type == gui::NodeType::Dense || layer.type == gui::NodeType::BatchNorm) && waveform &&
            dataset_node) {
            AddIssue(config, IssueLevel::Error,
                     "'" + layer.name + "' reads one row of values per clip, and with no Spectrogram, Mel Spectrogram "
                     "or MFCC after '" + dataset_node->name + "' the raw waveform reaches it as samples x 1: add a "
                     "feature node after the Data Loader, start the model with a Conv1D (with a stride), or put a "
                     "Flatten before it",
                     dataset_node->id, dataset_node->name, errors::Compiler::AudioFeaturesMissing);
        } else if (layer.type == gui::NodeType::Dense || layer.type == gui::NodeType::BatchNorm) {
            AddIssue(config, IssueLevel::Error,
                     "'" + layer.name + "' reads one row of values per clip, and the audio features reach it as "
                     "frames x bins: put a Flatten before it" +
                         (layer.type == gui::NodeType::Dense ? " (or use Time Distributed, a Dense on every frame)" : ""),
                     layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
        } else if ((layer.type == gui::NodeType::Reshape || layer.type == gui::NodeType::View) && !features.empty() &&
                   features[0] != features[1] && layer.output_shape.size() == 3 &&
                   layer.output_shape[0] == features[1] && layer.output_shape[1] == features[0]) {
            AddIssue(config, IssueLevel::Warning,
                     "'" + layer.name + "' reads the audio features as bins x frames, and they are frames x bins: it "
                     "mixes values of different frames. Use " + std::to_string(features[0]) + "," +
                         std::to_string(features[1]) + "," + std::to_string(layer.output_shape[2]),
                     layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
        }
    }
    if (config.audio_preprocessing.clip_mode == AudioClipMode::Whole && !features.empty())
        CheckWholeClipLayers(config, features, branched,
                             dataset_node && gui::IsPairedSpeechDataInput(*dataset_node));
}

void ApplyTextInputShape(TrainingConfiguration& config) {
    if (config.preprocessing_domain != PreprocessingDomain::Text) {
        return;
    }

    int max_length = config.text_preprocessing.max_length;
    if (max_length <= 0) {
        max_length = 1;
    }

    config.input_shape = {static_cast<size_t>(max_length)};
    config.input_size = static_cast<size_t>(max_length);
}

bool ParseBoolParam(const std::map<std::string, std::string>& params,
                    const std::string& key,
                    bool fallback = false) {
    auto it = params.find(key);
    if (it == params.end()) {
        return fallback;
    }
    return it->second == "true" || it->second == "1";
}

size_t ParseSizeParam(const std::map<std::string, std::string>& params,
                      const std::string& key,
                      size_t fallback) {
    auto it = params.find(key);
    if (it == params.end()) {
        return fallback;
    }
    try {
        const int parsed = std::stoi(it->second);
        return parsed > 0 ? static_cast<size_t>(parsed) : fallback;
    } catch (...) {
        return fallback;
    }
}

// The Quality Analyzer's verdict on the run's images at the Resize size
// (its files to leave out, or why there is none); empty without the node.
std::optional<GraphImageQualityResult> ImageQualityVerdict(const TrainingConfiguration& config,
                                                           const std::vector<gui::MLNode>& nodes) {
    if (config.image_quality_node_id < 0 || !GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Image))
        return std::nullopt;
    const gui::MLNode* quality = FindNodeById(nodes, config.image_quality_node_id);
    if (!quality) return std::nullopt;
    const auto decoded = DecodedImageShape(config);
    return GraphImageQuality(config.dataset_name, static_cast<int>(decoded.width), static_cast<int>(decoded.height),
                             quality->parameters);
}

// The classes in each part of the run's Data Split, counted once per compile
// (class_part_counts.h). Asked for only by a Cosine Dense and by whole classes
// apart: a table's label column is read for it.
const ClassPartCounts& ClassPartsOf(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                                    const std::vector<gui::NodeLink>& links, const gui::MLNode* dataset_node) {
    if (!config.class_parts) {
        // The files a Quality Analyzer leaves out are in no part.
        if (const auto verdict = ImageQualityVerdict(config, nodes); verdict && verdict->error.empty())
            AddExcludedFiles(config.excluded_files, verdict->excluded);
        config.class_parts = CountClassParts(
            config, config.training_data_needs_pipeline_run ||
                        (dataset_node && DataStepReadsTheSource(nodes, links, dataset_node->id)));
    }
    return *config.class_parts;
}

// An Attentive Pool's settings and shape: [steps, channels] to the channels'
// means, then their stds.
std::vector<size_t> CompileAttentivePool(const gui::MLNode& node, const std::vector<size_t>& sample,
                                         TrainingConfiguration& config) {
    try {
        (void)ResolveAttentivePool(node.parameters);
    } catch (const std::invalid_argument& error) {
        AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + error.what(), node.id, node.name,
                 errors::Compiler::InvalidParameter);
    }
    if (sample.size() == 2) return {2 * sample[1]};
    if (!sample.empty())
        AddIssue(config, IssueLevel::Error,
                 "'" + node.name + "' pools steps over time, [steps, channels], and gets [" + ShapeListText(sample) +
                     "]: put it after a Conv1D or a recurrent layer that returns its sequences, or on audio features",
                 node.id, node.name, errors::Compiler::TensorShapeMismatch);
    return sample;
}

// A Cosine Dense's settings, classes and shape: [features] to one value per
// class, the Train classes counted from the data unless they are typed.
std::vector<size_t> CompileCosineDense(const gui::MLNode& node, const std::vector<size_t>& sample,
                                       const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                       const gui::MLNode* dataset_node, TrainingConfiguration& config,
                                       CompiledLayer& layer) {
    const auto refuse = [&](const std::string& words, const char* code) {
        AddIssue(config, IssueLevel::Error, "'" + node.name + "' " + words, node.id, node.name, code);
    };
    if (sample.size() > 1)
        refuse("reads one row of numbers per sample and gets [" + ShapeListText(sample) +
                   "]: end the steps first with an Attentive Pool or a Global Avg Pool, or put a Flatten before it",
               errors::Compiler::TensorShapeMismatch);
    CosineDenseSettings settings;
    try {
        settings = ResolveCosineDense(node.parameters);
    } catch (const std::invalid_argument& error) {
        AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + error.what(), node.id, node.name,
                 errors::Compiler::InvalidParameter);
        return {};
    }
    const ClassPartCounts& counts = ClassPartsOf(config, nodes, links, dataset_node);
    const ClassWords words = ClassWordsFor(counts.recordings);
    const size_t train = counts.known ? counts.ModelClasses() : 0;
    if (settings.counted) {
        if (!counts.known) {
            refuse("has one output for each Train class, and they cannot be counted: " + counts.reason +
                       ". Set Classes to Typed to type their number",
                   errors::Compiler::InvalidParameter);
            return {};
        }
        if (train < 2) {
            refuse("has one output for each Train class, and Train has " + std::to_string(train) + " " +
                       (train == 1 ? words.one : words.many) + ": it needs two at least",
                   errors::Compiler::LabelOutputShapeMismatch);
            return {};
        }
    } else if (counts.known && settings.classes != train) {
        refuse("has " + std::to_string(settings.classes) + " classes typed, and Train has " + std::to_string(train) +
                   " " + (train == 1 ? words.one : words.many) +
                   ": set Classes to One for each Train class, or type " + std::to_string(train),
               errors::Compiler::LabelOutputShapeMismatch);
    }
    layer.units = static_cast<int>(settings.counted ? train : settings.classes);
    return {static_cast<size_t>(layer.units)};
}

// Each Angular Margin Loss reads a Cosine Dense, whose scale is the loss's too
// (the loss has none of its own to set).
void CompileAngularMarginLosses(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                const std::vector<const gui::MLNode*>& loss_nodes, TrainingConfiguration& config) {
    for (size_t i = 0; i < loss_nodes.size() && i < config.losses.size(); ++i) {
        const gui::MLNode& loss = *loss_nodes[i];
        if (loss.type != gui::NodeType::AngularMarginLoss) continue;
        try {
            (void)ResolveAngularMargin(loss.parameters);
        } catch (const std::invalid_argument& error) {
            AddIssue(config, IssueLevel::Error, "'" + loss.name + "': " + error.what(), loss.id, loss.name,
                     errors::Compiler::InvalidParameter);
        }
        const gui::MLNode* source = PredictionSourceOf(loss, nodes, links);
        if (!source) continue;  // refused as an unlinked loss
        if (source->type != gui::NodeType::CosineDense) {
            AddIssue(config, IssueLevel::Error,
                     "'" + loss.name + "' needs a Cosine Dense before it, which says how well the direction of the "
                     "numbers fits each class and gives the scale; '" + source->name + "' feeds it. Put a Cosine "
                     "Dense between them (or in its place), or use Cross Entropy",
                     loss.id, loss.name, errors::Compiler::InvalidConnectivity);
            continue;
        }
        char text[32];
        try {
            std::snprintf(text, sizeof(text), "%.9g", ResolveCosineDense(source->parameters).scale);
        } catch (const std::invalid_argument&) {
            continue;  // refused on the Cosine Dense
        }
        config.losses[i].params[kMarginScaleParameter] = text;
        if (i == 0) config.loss_params[kMarginScaleParameter] = text;
    }
}

// The Data Split makes its parts of whole classes (TOFIX251 251.21e): what
// that needs of the graph and of the data, by the counts of the split training
// makes, on the Data Split node.
void CompileWholeClasses(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const gui::MLNode* dataset_node, TrainingConfiguration& config) {
    if (!config.dataset_roles.policy.whole_classes) return;
    const gui::MLNode* split_node = FindNodeById(nodes, config.data_split_node_id);
    const int node_id = split_node ? split_node->id : -1;
    const std::string node_name = split_node ? split_node->name : std::string("Data Split");
    const std::string head = "'" + node_name + "' keeps whole classes apart, ";
    const auto refuse = [&](const std::string& words) {
        AddIssue(config, IssueLevel::Error, head + words, node_id, node_name, errors::Data::InvalidSplit);
    };
    const std::string rows = "set Parts are made of to Rows";
    if (config.HasFields() || config.sequence_batch.enabled || config.is_time_series ||
        GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Sparse) ||
        GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Text)) {
        refuse("and this data does not give each row one class to keep together: " + rows);
        return;
    }
    if (RunTargetForm(config) != TargetForm::ClassIndex) {
        refuse(config.image_augmentation.mix != image::BatchMix::None
                   ? "and mixup and cutmix mix the classes of two images: turn the mixing off, or " + rows
                   : "and the loss does not read one class per row: " + rows + ", or train with a class loss (Angular "
                     "Margin Loss, Cross Entropy)");
        return;
    }
    for (const auto& [role, part] : {std::pair{&config.dataset_roles.dev, "Validation"},
                                     std::pair{&config.dataset_roles.test, "Test"}})
        if (role->IsSupplied())
            refuse(std::string("so it makes ") + part + " itself, of classes that are not in Train: unlink its " + part +
                   " Dataset input, or " + rows);
    const float shares[3] = {config.train_ratio, config.val_ratio, config.test_ratio};
    const bool judged = shares[1] > 0.0f || shares[2] > 0.0f;
    // A metric-learning loss has no class outputs and judges any class.
    if (judged && config.metric_sampling == MetricSampling::None && !(config.pair_metrics && config.pair_every_pair))
        refuse(std::string("so Validation and Test hold classes the model has no output for, and nothing here would "
                           "judge the run: ") +
               (config.pair_metrics ? "set the Pair Metrics node's Pairs to Every pair of the part"
                                    : "add a Pair Metrics node over every pair of the part, on the layer before the "
                                      "class outputs") +
               ", or " + rows);

    // Rows a group column keeps together stay together with their class.
    const std::string& column = config.dataset_roles.policy.group_column;
    if (const auto clips = GraphAudioClipsOf(config.dataset_name);
        !column.empty() && clips && clips->manifest && clips->manifest->group_column == column) {
        const std::vector<int64_t> groups = clips->manifest->Groups();
        const std::vector<int> labels = clips->manifest->Labels();
        std::map<int64_t, int> class_of;
        for (const size_t row : clips->manifest->UsableRows()) {
            if (groups[row] < 0) continue;
            const auto [it, fresh] = class_of.emplace(groups[row], labels[row]);
            if (fresh || it->second == labels[row]) continue;
            refuse("and the Data Input keeps the rows of each '" + column +
                   "' together, one of which has rows of two classes: pick no group column, or " + rows);
            break;
        }
    }

    if (!column.empty() && !config.training_data_needs_pipeline_run)
        if (const GroupPartCounts groups = CountGroupParts(config); !groups.problem.empty()) refuse("and " + groups.problem);

    const ClassPartCounts& counts = ClassPartsOf(config, nodes, links, dataset_node);
    if (!counts.known) {
        AddIssue(config, IssueLevel::Info, head + "and the classes of each part are not known yet: " + counts.reason,
                 node_id, node_name);
        return;
    }
    const ClassWords words = ClassWordsFor(counts.recordings);
    const char* parts[3] = {"Train", "Validation", "Test"};
    bool enough = true;
    for (size_t p = 0; p < 3; ++p) {
        if (shares[p] <= 0.0f) continue;
        if (counts.classes_in[p] < 2) {
            enough = false;
            refuse("and " + std::string(parts[p]) + " has " + std::to_string(counts.classes_in[p]) + " of the " +
                   std::to_string(counts.classes) + " " + words.many + ": a part needs two at least, to tell one from "
                   "another. Give it a larger share, add more " + words.many + ", or " + rows);
        } else if (p > 0 && counts.rows[p] <= counts.classes_in[p]) {
            enough = false;
            refuse("and each " + std::string(words.one) + " in " + parts[p] + " has one row only: comparing them "
                   "needs two " + words.items + " of one " + words.one + ". Add more " + words.items + ", or " + rows);
        }
    }
    // The class outputs are the Train classes (a Cosine Dense says so itself).
    const bool cosine = std::any_of(config.layers.begin(), config.layers.end(), [](const CompiledLayer& layer) {
        return layer.type == gui::NodeType::CosineDense;
    });
    if (enough && !cosine && config.metric_sampling == MetricSampling::None && config.output_size > 0 &&
        config.output_size != counts.ModelClasses())
        refuse("so the model learns the " + std::to_string(counts.ModelClasses()) + " " + words.many +
               " in Train, and it has " + std::to_string(config.output_size) + " class outputs: give the last layer " +
               std::to_string(counts.ModelClasses()) + ", or use a Cosine Dense, which counts them");
    if (enough && counts.classes_in[0] < 100)
        AddIssue(config, IssueLevel::Warning,
                 "Train has " + std::to_string(counts.classes_in[0]) + " " + words.many +
                     ". A model that learns from fewer than about 100 knows these " + words.many + ", not " + words.many +
                     " in general: expect it to do worse on new ones, or add more",
                 node_id, node_name, errors::Data::InvalidSplit);

    auto& manifest = config.dataset_roles.manifest;
    manifest.train_rows = static_cast<int64_t>(counts.rows[0]);
    manifest.dev_rows = static_cast<int64_t>(counts.rows[1]);
    manifest.test_rows = static_cast<int64_t>(counts.rows[2]);
    const auto three = [](const std::array<size_t, 3>& n) {
        return CountText(n[0]) + " / " + CountText(n[1]) + " / " + CountText(n[2]);
    };
    AddIssue(config, IssueLevel::Info,
             "Whole classes: " + three(counts.classes_in) + " " + words.many + " and " + three(counts.rows) + " " +
                 words.items + " in Train / Validation / Test" +
                 (config.dataset_roles.policy.shuffle ? " (seed " + std::to_string(config.split_seed) + ")."
                                                      : std::string(", in file order.")),
             node_id, node_name);
}

// "'Conv b' changes the number of steps (12 to 10). Use ..." for a path whose
// windows do not keep every length.
std::string StepsChangedText(const TrainingConfiguration& config, const SequencePath& path) {
    std::string counts;
    if (path.longest > 0)
        counts = " (" + std::to_string(path.longest) + " to " + std::to_string(path.rule.StepsOf(path.longest)) + ")";
    return "'" + config.layers[path.windows.back().layer].name + "' changes the number of steps" + counts +
           ". Use padding 'same' and stride 1 in the Conv1D and pool layers before it";
}

// Where the lengths stopped that do not reach layer `index` (SequenceLengthsStop).
std::string LengthsStopText(const TrainingConfiguration& config, size_t index, size_t stop) {
    if (stop == index) return "they do not reach it";
    return "they stop at '" + config.layers[stop].name + "', which does not keep the padded steps apart";
}

// What the layers on sequence paths (sequence_paths.h) make of a Conv1D's
// steps: merges whose paths keep different steps of a shorter row, layers that
// cannot read those steps, and windows that reach what they should not.
void CheckSequencePaths(TrainingConfiguration& config) {
    const SequencePaths paths = ResolveSequencePaths(config);
    const auto refuse = [&config](const CompiledLayer& layer, const std::string& message) {
        AddIssue(config, IssueLevel::Error, message, layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
    };
    if (paths.invalid_window) {
        const auto& layer = config.layers[*paths.invalid_window];
        refuse(layer, "'" + layer.name + "' exceeds the sequence length rule range. Reduce the strides or padding");
        return;
    }
    if (RunHasSequenceLengths(config))
        for (const SequenceMergeDifference& difference : paths.differences) {
            if (StepsHaveOneLength(config, difference.first)) continue;
            const auto merge = std::find_if(
                config.graph_plan.nodes.begin(), config.graph_plan.nodes.end(),
                [&](const CompiledGraphNode& node) { return node.node_id == difference.merge_node; });
            AddIssue(config, IssueLevel::Error, SequenceMergeRefusal(config, difference), merge->node_id, merge->name,
                     errors::Compiler::TensorShapeMismatch);
        }
    const bool has_windows = HasSequenceWindowLayer(config);
    for (size_t i = 0; i < config.layers.size(); ++i) {
        const CompiledLayer& layer = config.layers[i];
        const SequencePath& path = paths.inputs[i];
        if (has_windows && path.steps && layer.type == gui::NodeType::Dense && layer.input_shape.size() == 2)
            refuse(layer, "'" + layer.name + "' reads one row of values per sample, and " +
                              (path.conv_steps ? "a Conv1D's or a pool's" : "a sequence's") +
                              " steps reach it: use Time Distributed, a Dense on every step, or end them with a "
                              "Flatten, a Global Avg / Max Pool or an Attentive Pool");
        // Its slopes act on dimension 1, the steps of [N, L, C].
        if (path.conv_steps && layer.type == gui::NodeType::PReLU &&
            ParseSizeParam(layer.parameters, "num_parameters", 1) != 1)
            refuse(layer, "'" + layer.name + "' on a Conv1D's steps needs one shared slope (num_parameters = 1)");
        if (spatial::IsSequenceWindowLayer(layer.type)) {
            if (const auto stop = SequenceLengthsStop(config, i))
                AddIssue(config, IssueLevel::Warning,
                         "'" + layer.name + "' slides over every step of each row, the padding included: the batches "
                         "carry each row's length, but " + LengthsStopText(config, i, *stop) +
                             ". Put it before that layer, or give rows of one length",
                         layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
            const SequenceWindow window = SequenceWindowOf(layer);
            if (config.sequence_batch.create_causal_lm_targets && window.dilation * (window.kernel - 1) > window.padding)
                AddIssue(config, IssueLevel::Warning,
                         "'" + layer.name + "' reads the tokens after each token too, and the targets are the next "
                         "tokens: the model sees what it must predict, and its loss falls without it learning to. Use "
                         "a causal attention or a recurrent layer instead",
                         layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
        }
        if (layer.type != gui::NodeType::LengthRegulator && layer.type != gui::NodeType::MonotonicAlignment &&
            layer.type != gui::NodeType::DurationAverage)
            continue;
        for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
            const auto from = paths.outputs.find(edge.from_node_id);
            if (edge.to_node_id != layer.node_id || from == paths.outputs.end() || !from->second.origin ||
                from->second.rule.KeepsEveryLength())
                continue;
            refuse(layer, "'" + layer.name + "' needs every character and frame of its inputs, but " +
                              StepsChangedText(config, from->second));
            break;
        }
    }
}

void AddBackendPlacementReports(TrainingConfiguration& config) {
    // The Compile report asks the providers about the device a run would
    // bind (the route chosen in Preferences > Devices), not about the calling
    // thread's ArrayFire state; the executable plan asks again for the device
    // the run binds.
    const NeuralDeviceTarget compile_target = RequestedRouteNeuralTarget();
    // A sequential model's chains of Dense layers, fused where the registry
    // names a provider for them (the run plans them the same way)
    const DenseChainPlan dense_chains = PlanDenseChains(config, compile_target);
    const auto length_readers = RunHasSequenceLengths(config) ? LayersReadingSequenceLengths(config)
                                                              : std::vector<bool>{};
    for (size_t layer_index = 0; layer_index < config.layers.size(); ++layer_index) {
        const auto& layer = config.layers[layer_index];
        const bool reads_lengths = !length_readers.empty() && length_readers[layer_index];
        if (layer.type == gui::NodeType::PluginCustom) {
            config.backend_placements.push_back(
                backend_placement::BuildExtensionPlacement(layer));
            continue;
        }
        const auto capability = backend_placement::ClassifyLayer(layer);
        switch (capability.kind) {
            case backend_placement::LayerCapabilityKind::ArrayFireTensor:
            {
                auto placement =
                    backend_placement::BuildArrayFireTensorPlacement(layer);
                // Conv2D and attention ask a provider at run time too.
                ApplyProviderPlacement(placement, layer.type, compile_target,
                                       ProviderRequestsForLayer(config, layer_index, compile_target, reads_lengths),
                                       LayerProviderShapesKnown(config, layer_index), reads_lengths);
                if (const DenseChain* chain = StampDenseChainPath(placement, config, dense_chains, layer_index,
                                                                  compile_target.platform)) {
                    placement.expected_backend = "native provider " + chain->provider_id;
                    placement.fallback_backend = "ArrayFire";
                    placement.status = BackendPlacementStatus::Gpu;
                    placement.reason_code = BackendPlacementReason::NativeProviderSelected;
                }
                config.backend_placements.push_back(placement);
                if (placement.status == BackendPlacementStatus::Cpu) {
                    AddIssue(config, IssueLevel::Warning,
                             placement.explanation + " Reason code: " +
                                 placement.reason_code + ".",
                             layer.node_id, layer.name);
                }
                continue;
            }
            case backend_placement::LayerCapabilityKind::UnsupportedSequentialModelLayer:
                config.backend_placements.push_back(
                    backend_placement::BuildUnsupportedSequentialModelPlacement(
                        layer,
                        ResolvePipelineUnsupportedSequentialModelLayerReason(
                            layer.type)));
                continue;
            case backend_placement::LayerCapabilityKind::Unclassified:
            {
                auto placement =
                    backend_placement::BuildUnclassifiedPlacement(layer);
                config.backend_placements.push_back(placement);
                AddIssue(config, IssueLevel::Warning,
                         placement.explanation + " Reason code: " +
                             placement.reason_code + ".",
                         layer.node_id, layer.name);
                continue;
            }
            case backend_placement::LayerCapabilityKind::TimeDistributedSequenceWrapper:
            {
                auto placement =
                    backend_placement::BuildTimeDistributedSequenceWrapperPlacement(
                        layer);
                config.backend_placements.push_back(placement);
                AddIssue(config, IssueLevel::Warning,
                         placement.explanation + " Reason code: " +
                             placement.reason_code + ".",
                         layer.node_id, layer.name);
                continue;
            }
            case backend_placement::LayerCapabilityKind::Recurrent:
                break;
        }

        // LSTM / GRU / RNN run on the device: the native provider op where it
        // serves the run's device and the exact tuple, else the ArrayFire
        // per-timestep plan (every backend, CUDA included; no CPU path).
        const bool bidirectional =
            ParseBoolParam(layer.parameters, "bidirectional", false);
        BackendPlacementEntry placement =
            backend_placement::BuildArrayFireTensorPlacement(layer);
        placement.explanation += std::string(" Staged plan: ") +
                                 RecurrentStagedArrayFirePlanName + ".";
        backend_placement::StampDeclaredExecutionMode(
            placement,
            DeclaredGpuExecutionMode(GpuOperationFamily::Recurrent));
        if (bidirectional) {
            placement.explanation +=
                " Bidirectional runs as split forward/reverse branches; "
                "the native provider verdict below applies per branch.";
        }
        ApplyProviderPlacement(placement, layer.type, compile_target,
                               ProviderRequestsForLayer(config, layer_index, compile_target, reads_lengths),
                               LayerProviderShapesKnown(config, layer_index), reads_lengths);
        config.backend_placements.push_back(placement);
    }

    for (const int graph_op_node_id : config.graph_op_node_ids) {
        auto it = std::find_if(
            config.graph_plan.nodes.begin(),
            config.graph_plan.nodes.end(),
            [graph_op_node_id](const CompiledGraphNode& node) {
                return node.node_id == graph_op_node_id;
            });
        if (it == config.graph_plan.nodes.end()) {
            continue;
        }
        config.backend_placements.push_back(
            backend_placement::BuildGraphRuntimePlacement(*it));
    }
}

void FinalizePinMemoryTransferStatus(TrainingConfiguration& config) {
    auto& status = config.pin_memory_transfer;
    if (!status.requested) {
        return;
    }

    const auto summary = config.SummarizeBackendPlacements();
    const bool cpu_only =
        summary.total > 0 && summary.cpu == summary.total;
    if (cpu_only) {
        status.backend = "CPU";
        status.effective_mode =
            PinMemoryTransferMode::PinnedRequestedButNotApplicable;
        status.reason_code =
            PinMemoryTransferReason::CpuBackendNotApplicable;
        status.message =
            "DataLoader pin_memory=true is not applicable because the compiled "
            "training placement is CPU-only; regular host memory will be used";
    } else {
        status.backend =
            (summary.gpu > 0 || summary.mixed > 0 || summary.risk > 0)
                ? "gpu"
                : "auto";
        status.effective_mode =
            PinMemoryTransferMode::PinnedRequestedButUnsupported;
        status.reason_code =
            PinMemoryTransferReason::BackendUnavailable;
        status.message =
            "DataLoader pin_memory=true is unsupported by current batchers and "
            "will be ignored; serialized for compatibility only until a pinned "
            "host-memory transfer backend exists";
    }

    spdlog::warn("GraphCompiler: {}", status.message);
    AddIssue(config,
             IssueLevel::Warning,
             status.message,
             status.node_id,
             status.node_name);
}

bool ParseFloatParam(const std::map<std::string, std::string>& params,
                     const std::string& key,
                     float fallback,
                     float& value,
                     std::string& error) {
    auto it = params.find(key);
    if (it == params.end() || it->second.empty()) {
        value = fallback;
        return true;
    }

    try {
        size_t parsed_chars = 0;
        value = std::stof(it->second, &parsed_chars);
        if (parsed_chars != it->second.size()) {
            error = key + " must be a float";
            return false;
        }
        if (!std::isfinite(value)) {
            error = key + " must be finite";
            return false;
        }
        return true;
    } catch (...) {
        error = key + " must be a float";
        return false;
    }
}

bool IsSchedulerNode(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::StepLR:
        case gui::NodeType::CosineAnnealing:
        case gui::NodeType::ReduceOnPlateau:
        case gui::NodeType::ExponentialLR:
        case gui::NodeType::WarmupScheduler:
            return true;
        default:
            return false;
    }
}

// Scheduler nodes (TOFIX140 A3): the one node fed by the training optimizer
// becomes config.scheduler, which TrainingExecutor attaches, steps on its
// cadence and checkpoints. Parameters follow torch.optim.lr_scheduler; the
// ranges are TrainingSchedulerSpec's own (ValidateTrainingSchedulerSpec).
void ExtractSchedulerConfiguration(const std::vector<gui::MLNode>& nodes,
                                   const std::vector<gui::NodeLink>& links,
                                   const gui::MLNode* optimizer_node,
                                   TrainingConfiguration& config) {
    std::vector<const gui::MLNode*> attached;
    for (const auto& node : nodes) {
        if (!IsSchedulerNode(node.type)) continue;
        const bool fed_by_optimizer =
            optimizer_node && std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                return link.to_node == node.id && link.from_node == optimizer_node->id;
            });
        if (!fed_by_optimizer) {
            AddIssue(config, IssueLevel::Error,
                     "Scheduler '" + node.name + "' is not connected to the training optimizer: link the "
                     "optimizer's output to its Optimizer input",
                     node.id, node.name, errors::Compiler::InvalidConnectivity);
            continue;
        }
        attached.push_back(&node);
    }
    if (attached.empty()) return;
    const gui::MLNode& node = *attached.front();
    if (attached.size() > 1) {
        for (size_t i = 1; i < attached.size(); ++i) {
            AddIssue(config, IssueLevel::Error,
                     "The optimizer already has the scheduler '" + node.name + "'; one scheduler per optimizer: "
                     "remove '" + attached[i]->name + "'",
                     attached[i]->id, attached[i]->name, errors::Compiler::InvalidConnectivity);
        }
        return;
    }
    if (config.lr_schedule != "none") {
        AddIssue(config, IssueLevel::Error,
                 "The optimizer's lr_schedule (" + config.lr_schedule + ") and the scheduler '" + node.name +
                 "' both set the learning rate: set lr_schedule to none or remove the scheduler",
                 node.id, node.name, errors::Compiler::InvalidParameter);
        return;
    }

    bool ok = true;
    const auto number = [&](const char* key, const char* fallback) {
        const auto it = node.parameters.find(key);
        const std::string text = it == node.parameters.end() || it->second.empty() ? fallback : it->second;
        try {
            size_t used = 0;
            const double value = std::stod(text, &used);
            if (used == text.size() && std::isfinite(value)) return value;
        } catch (const std::exception&) {
        }
        AddIssue(config, IssueLevel::Error,
                 "Invalid scheduler parameter '" + std::string(key) + "': '" + text + "' is not a number",
                 node.id, node.name, errors::Compiler::InvalidParameter);
        ok = false;
        return 0.0;
    };
    const auto whole = [&](const char* key, const char* fallback) {
        const double value = number(key, fallback);
        if (value != std::floor(value) || std::abs(value) > std::numeric_limits<int>::max()) {
            AddIssue(config, IssueLevel::Error,
                     "Invalid scheduler parameter '" + std::string(key) + "': must be a whole number",
                     node.id, node.name, errors::Compiler::InvalidParameter);
            ok = false;
            return 0;
        }
        return static_cast<int>(value);
    };

    TrainingSchedulerSpec spec;
    switch (node.type) {
        case gui::NodeType::StepLR:
            spec = StepLRSchedulerSpec{whole("step_size", "10"), number("gamma", "0.1")};
            break;
        case gui::NodeType::CosineAnnealing:
            spec = CosineAnnealingLRSchedulerSpec{whole("T_max", "100"), number("eta_min", "0")};
            break;
        case gui::NodeType::ExponentialLR:
            spec = ExponentialLRSchedulerSpec{number("gamma", "0.95")};
            break;
        case gui::NodeType::ReduceOnPlateau: {
            ReduceLROnPlateauSchedulerSpec plateau;
            plateau.mode = "min";  // it watches the validation loss
            plateau.factor = number("factor", "0.1");
            plateau.patience = whole("patience", "10");
            plateau.threshold = number("threshold", "0.0001");
            plateau.min_lr = number("min_lr", "0");
            spec = plateau;
            if (config.val_ratio <= 0.0f && !config.dataset_roles.dev.IsSupplied()) {
                AddIssue(config, IssueLevel::Error,
                         "Reduce LR steps on the validation loss, and this graph has no validation data: set "
                         "Data Split val_ratio above 0 or supply a Dev dataset",
                         node.id, node.name, errors::Compiler::InvalidParameter);
                ok = false;
            }
            break;
        }
        default: {  // WarmupScheduler: torch LinearLR(start_factor, 1.0, total_iters=warmup_epochs)
            const double start_factor = number("start_factor", "0.1");
            if (ok && (start_factor <= 0.0 || start_factor > 1.0)) {
                AddIssue(config, IssueLevel::Error,
                         "Invalid scheduler parameter 'start_factor': must be above 0 and at most 1",
                         node.id, node.name, errors::Compiler::InvalidParameter);
                ok = false;
            }
            spec = LinearWarmupLRSchedulerSpec{whole("warmup_epochs", "5"), config.learning_rate,
                                               start_factor * config.learning_rate};
            break;
        }
    }
    if (!ok) return;
    std::string error;
    if (!ValidateTrainingSchedulerSpec(spec, error)) {
        AddIssue(config, IssueLevel::Error, "Scheduler '" + node.name + "': " + error, node.id, node.name,
                 errors::Compiler::InvalidParameter);
        return;
    }
    config.scheduler = spec;
    config.scheduler_node_id = node.id;
}

bool IsRegularizationNode(gui::NodeType type) {
    return type == gui::NodeType::L1Regularization || type == gui::NodeType::L2Regularization ||
           type == gui::NodeType::ElasticNet;
}

// Regularization nodes (TOFIX140 A4): the one node wired loss -> node ->
// optimizer becomes config.regularization_l1/l2, whose gradient
// TrainingExecutor adds to every optimizer step.
void ExtractRegularizationConfiguration(const std::vector<gui::MLNode>& nodes,
                                        const std::vector<gui::NodeLink>& links,
                                        const gui::MLNode* loss_node,
                                        const gui::MLNode* optimizer_node,
                                        TrainingConfiguration& config) {
    const auto linked = [&](int from, int to) {
        return std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
            return link.from_node == from && link.to_node == to;
        });
    };
    std::vector<const gui::MLNode*> attached;
    for (const auto& node : nodes) {
        if (!IsRegularizationNode(node.type)) continue;
        if (!loss_node || !optimizer_node || !linked(loss_node->id, node.id) ||
            !linked(node.id, optimizer_node->id)) {
            AddIssue(config, IssueLevel::Error,
                     "Regularization '" + node.name + "' must sit between the training loss and the optimizer: "
                     "link the loss's output to its Loss input and its Loss output to the optimizer's Loss input",
                     node.id, node.name, errors::Compiler::InvalidConnectivity);
            continue;
        }
        attached.push_back(&node);
    }
    if (attached.empty()) return;
    const gui::MLNode& node = *attached.front();
    if (attached.size() > 1) {
        for (size_t i = 1; i < attached.size(); ++i) {
            AddIssue(config, IssueLevel::Error,
                     "The loss already has the regularization '" + node.name + "'; one per loss (Elastic Net "
                     "combines L1 and L2): remove '" + attached[i]->name + "'",
                     attached[i]->id, attached[i]->name, errors::Compiler::InvalidConnectivity);
        }
        return;
    }

    bool ok = true;
    const auto number = [&](const char* key, const char* fallback, double low, double high,
                            const char* range) {
        const auto it = node.parameters.find(key);
        const std::string text = it == node.parameters.end() || it->second.empty() ? fallback : it->second;
        try {
            size_t used = 0;
            const double value = std::stod(text, &used);
            if (used == text.size() && std::isfinite(value) && value >= low && value <= high) return value;
        } catch (const std::exception&) {
        }
        AddIssue(config, IssueLevel::Error,
                 "Invalid regularization parameter '" + std::string(key) + "': '" + text +
                     "' must be a number from " + range,
                 node.id, node.name, errors::Compiler::InvalidParameter);
        ok = false;
        return 0.0;
    };
    const double lambda = number("lambda", "0.01", 0.0, 1.0e6, "0 to 1000000");
    double l1_ratio = node.type == gui::NodeType::L1Regularization ? 1.0 : 0.0;
    if (node.type == gui::NodeType::ElasticNet) l1_ratio = number("l1_ratio", "0.5", 0.0, 1.0, "0 to 1");
    if (!ok) return;
    const double l1 = lambda * l1_ratio;
    const double l2 = lambda * (1.0 - l1_ratio);
    if (!optimizer_detail::ValidNonNegative(l1) || !optimizer_detail::ValidNonNegative(l2) ||
        (lambda > 0.0 && ((l1_ratio > 0.0 && l1 == 0.0) || (l1_ratio < 1.0 && l2 == 0.0)))) {
        AddIssue(config, IssueLevel::Error, "Regularization coefficient would round to zero in Float32",
                 node.id, node.name, errors::Compiler::InvalidParameter);
        return;
    }
    config.regularization_l1 = static_cast<float>(l1);
    config.regularization_l2 = static_cast<float>(l2);
    config.regularization_node_id = node.id;
}

// Metric learning (TOFIX140 A5): a Pair / Triplet Dataset Builder on the
// training path and its loss come as a pair; together they set
// config.metric_sampling, which TrainingExecutor turns into a
// MetricBatchSampler around every batcher.
struct MetricLossSpec {
    gui::NodeType loss;
    gui::NodeType builder;
    const char* loss_name;
    const char* builder_name;
    const char* stack;
    MetricSampling sampling;
    double low;
    bool low_inclusive;
    double high;
    const char* range_text;
    const char* default_margin;
};

constexpr MetricLossSpec kMetricLossSpecs[] = {
    {gui::NodeType::TripletLoss, gui::NodeType::TripletDatasetBuilder, "Triplet Loss", "Triplet Dataset Builder",
     "[anchors; positives; negatives]", MetricSampling::Triplets, 0.0, false, 1.0e6,
     "greater than 0, up to 1000000", "1.0"},
    {gui::NodeType::ContrastiveLoss, gui::NodeType::PairDatasetBuilder, "Contrastive Loss", "Pair Dataset Builder",
     "[firsts; seconds]", MetricSampling::Pairs, 0.0, true, 1.0e6, "from 0 to 1000000", "1.0"},
    {gui::NodeType::CosineEmbeddingLoss, gui::NodeType::PairDatasetBuilder, "Cosine Embedding Loss",
     "Pair Dataset Builder", "[firsts; seconds]", MetricSampling::Pairs, -1.0, true, 1.0, "from -1 to 1", "0.0"},
};

void ExtractMetricSamplingConfiguration(const std::vector<gui::MLNode>& nodes,
                                        const std::unordered_set<int>& training_path_ids,
                                        const gui::MLNode* loss_node,
                                        TrainingConfiguration& config) {
    std::vector<const gui::MLNode*> builders;
    for (const auto& node : nodes) {
        if ((node.type == gui::NodeType::PairDatasetBuilder || node.type == gui::NodeType::TripletDatasetBuilder) &&
            training_path_ids.count(node.id) > 0) {
            builders.push_back(&node);
        }
    }
    const MetricLossSpec* spec = nullptr;
    for (const auto& candidate : kMetricLossSpecs) {
        if (loss_node && loss_node->type == candidate.loss) spec = &candidate;
    }
    // A paired speech set gives its parts on named pins (TOFIX251 251.13); the
    // sampler stacks one input's rows by their class, which it has not.
    if (config.HasFields() && (!builders.empty() || spec)) {
        const gui::MLNode& named = builders.empty() ? *loss_node : *builders.front();
        AddIssue(config, IssueLevel::Error,
                 "'" + named.name + "' is metric learning, which pairs one input's rows by their class; a paired "
                 "speech set gives its parts on named pins, which metric learning does not read: remove it",
                 named.id, named.name, errors::Compiler::UnsupportedTrainingNode);
        return;
    }
    if (builders.empty()) {
        if (spec) {
            AddIssue(config, IssueLevel::Error,
                     std::string(spec->loss_name) + " '" + loss_node->name + "' needs a " + spec->builder_name +
                         " between the Data node and the encoder: it scores stacked " + spec->stack + " embeddings",
                     loss_node->id, loss_node->name, errors::Compiler::InvalidConnectivity);
        }
        return;
    }
    const gui::MLNode& builder = *builders.front();
    for (size_t i = 1; i < builders.size(); ++i) {
        AddIssue(config, IssueLevel::Error,
                 "The training path already has the dataset builder '" + builder.name + "'; remove '" +
                     builders[i]->name + "'",
                 builders[i]->id, builders[i]->name, errors::Compiler::InvalidConnectivity);
    }
    if (!spec || spec->builder != builder.type) {
        const bool triplets = builder.type == gui::NodeType::TripletDatasetBuilder;
        AddIssue(config, IssueLevel::Error,
                 std::string(triplets ? "Triplet Dataset Builder '" : "Pair Dataset Builder '") + builder.name +
                     (triplets ? "' feeds the model stacked [anchors; positives; negatives] rows, which only a "
                                 "Triplet Loss scores: use a Triplet Loss"
                               : "' feeds the model stacked [firsts; seconds] rows, which only a Contrastive or "
                                 "Cosine Embedding Loss scores: use one of them"),
                 builder.id, builder.name, errors::Compiler::InvalidConnectivity);
        return;
    }
    if (builders.size() > 1) return;

    const bool triplets = builder.type == gui::NodeType::TripletDatasetBuilder;
    const auto mining_it = builder.parameters.find("mining");
    const std::string mining = mining_it == builder.parameters.end() || mining_it->second.empty()
        ? "random" : mining_it->second;
    MetricMining metric_mining = MetricMining::Random;
    if (mining == "hard") {
        metric_mining = MetricMining::Hard;
    } else if (mining == "semi_hard" && triplets) {
        metric_mining = MetricMining::SemiHard;
    } else if (mining != "random") {
        AddIssue(config, IssueLevel::Error,
                 "Invalid mining '" + mining + "' on '" + builder.name + "': choose " +
                     (triplets ? "random, hard or semi_hard" : "random or hard"),
                 builder.id, builder.name, errors::Compiler::InvalidParameter);
        return;
    }

    const auto it = loss_node->parameters.find("margin");
    const std::string text =
        it == loss_node->parameters.end() || it->second.empty() ? spec->default_margin : it->second;
    double margin = 0.0;
    bool margin_ok = false;
    try {
        size_t used = 0;
        margin = std::stod(text, &used);
        margin_ok = used == text.size() && std::isfinite(margin) &&
                    (spec->low_inclusive ? margin >= spec->low : margin > spec->low) && margin <= spec->high;
    } catch (const std::exception&) {
    }
    if (!margin_ok) {
        AddIssue(config, IssueLevel::Error,
                 "Invalid " + std::string(spec->loss_name) + " margin '" + text + "': must be a number " +
                     spec->range_text,
                 loss_node->id, loss_node->name, errors::Compiler::InvalidParameter);
        return;
    }
    if (config.target.value_kind != TargetValueKind::Categorical) {
        AddIssue(config, IssueLevel::Error,
                 std::string(spec->loss_name) + " reads the label column as class ids; the graph turns it into a "
                 "non-categorical target",
                 loss_node->id, loss_node->name, errors::Compiler::InvalidConnectivity);
        return;
    }
    config.metric_sampling = spec->sampling;
    config.metric_mining = metric_mining;
    config.metric_builder_node_id = builder.id;
    // Pair accuracy calls a pair similar halfway between the loss's targets:
    // distance 0 vs the margin, cosine 1 vs the margin.
    if (spec->loss == gui::NodeType::ContrastiveLoss) {
        config.pair_decision_threshold = static_cast<float>(margin / 2.0);
    } else if (spec->loss == gui::NodeType::CosineEmbeddingLoss) {
        config.pair_decision_threshold = static_cast<float>((1.0 + margin) / 2.0);
    }
}

// The graph's side nodes (TOFIX140 A5, TOFIX251 251.21e): Pair / Retrieval
// Metrics measure the numbers a layer gives each row, Embedding Output writes
// them, Pair Score Output serves them. The layer is the model's output or any
// layer before it that gives one row of numbers per row of the data; the
// evaluation runs the model up to it, so all of them read the same one.
// `shape_of`: the sample shape after a layer or merge of the model, by node id.
void ExtractMetricEvaluationConfiguration(const std::vector<gui::MLNode>& nodes,
                                          const std::vector<gui::NodeLink>& links,
                                          const gui::MLNode* loss_node,
                                          const std::function<const std::vector<size_t>*(int)>& shape_of,
                                          TrainingConfiguration& config) {
    const auto source_of = [&](const gui::MLNode& node, size_t input) -> int {
        if (input >= node.inputs.size()) return -1;
        for (const auto& link : links) {
            if (link.to_node == node.id && link.to_pin == node.inputs[input].id) return link.from_node;
        }
        return -1;
    };
    const gui::NodePin* predictions = loss_node ? LossPredictionsPin(*loss_node) : nullptr;
    int model_output = -1;
    for (const auto& link : links)
        if (predictions && link.to_node == loss_node->id && link.to_pin == predictions->id) model_output = link.from_node;
    // The rows are compared by their class numbers.
    const bool classes = config.target.value_kind == TargetValueKind::Categorical && !config.HasFields() &&
                         !config.sequence_batch.enabled && !config.is_time_series;
    const gui::MLNode* first_side = nullptr;  // the first one that is linked right, and its layer
    int embedding_source = -1;
    const auto reads_layer = [&](const gui::MLNode& node, const std::string& what) {
        const std::string head = what + " '" + node.name + "' ";
        const auto refuse = [&](const std::string& words, const char* code) {
            AddIssue(config, IssueLevel::Error, head + words, node.id, node.name, code);
            return false;
        };
        if (node.id == model_output)
            return refuse("gives the loss nothing to train on: link the loss from the layer before it, and keep this "
                          "node beside it",
                          errors::Compiler::InvalidConnectivity);
        if (!classes)
            return refuse("compares rows by their class, and this graph's targets are not one class per row: remove it, "
                          "or train on classes",
                          errors::Compiler::InvalidConnectivity);
        const int source = source_of(node, 0);
        const gui::MLNode* layer = source < 0 ? nullptr : FindNodeById(nodes, source);
        const std::vector<size_t>* shape = layer ? shape_of(source) : nullptr;
        if (!layer || (!shape && source != model_output))
            return refuse(std::string(layer ? "reads '" + layer->name + "', which is no layer of the model"
                                            : "has nothing on its Embeddings input") +
                              ": link it from the layer whose numbers it reads, such as the Dense before the class "
                              "outputs",
                          errors::Compiler::InvalidConnectivity);
        if (shape && shape->size() > 1)
            return refuse("reads one row of numbers per sample, and '" + layer->name + "' gives [" +
                              ShapeListText(*shape) + "]: link it from a layer after the pooling or the Flatten",
                          errors::Compiler::TensorShapeMismatch);
        if (first_side && source != embedding_source)
            return refuse("reads '" + layer->name + "' and '" + first_side->name + "' reads '" + config.embedding_layer +
                              "': link both from the same layer",
                          errors::Compiler::InvalidConnectivity);
        if (!first_side) {
            first_side = &node;
            embedding_source = source;
            config.embedding_node_id = source == model_output ? -1 : source;
            config.embedding_layer = gui::EffectiveNodeName(*layer);
            config.embedding_size = shape && shape->size() == 1 ? shape->front() : 0;
        }
        return true;
    };
    bool seen_pair = false;
    bool seen_retrieval = false;
    bool seen_embedding_output = false;
    bool seen_pair_score_output = false;
    for (const auto& node : nodes) {
        const bool embedding_output = node.type == gui::NodeType::EmbeddingOutput;
        const bool pair_score_output = node.type == gui::NodeType::PairScoreOutput;
        const bool pair = node.type == gui::NodeType::PairMetrics;
        if (!embedding_output && !pair_score_output && !pair && node.type != gui::NodeType::RetrievalMetrics) continue;
        const std::string what = embedding_output    ? "Embedding Output"
                                 : pair_score_output ? "Pair Score Output"
                                 : pair              ? "Pair Metrics"
                                                     : "Retrieval Metrics";
        bool& seen = embedding_output    ? seen_embedding_output
                     : pair_score_output ? seen_pair_score_output
                     : pair              ? seen_pair
                                         : seen_retrieval;
        if (seen) {
            AddIssue(config, IssueLevel::Error, "The graph already has a " + what + " node; remove '" + node.name + "'",
                     node.id, node.name, errors::Compiler::InvalidConnectivity);
            continue;
        }
        seen = true;
        if (!reads_layer(node, what)) continue;
        const auto param = [&](const char* key, const char* fallback) {
            const auto it = node.parameters.find(key);
            return it == node.parameters.end() || it->second.empty() ? std::string(fallback) : it->second;
        };
        // A finite number, or none.
        const auto number = [](const std::string& text) -> std::optional<double> {
            try {
                size_t used = 0;
                const double value = std::stod(text, &used);
                if (used == text.size() && std::isfinite(value)) return value;
            } catch (const std::exception&) {
            }
            return std::nullopt;
        };
        const auto invalid = [&](const std::string& words) {
            AddIssue(config, IssueLevel::Error, words, node.id, node.name, errors::Compiler::InvalidParameter);
        };
        if (embedding_output) {
            const std::string partition = param("partition", "all");
            if (partition != "all" && partition != "train" && partition != "validation" && partition != "test") {
                invalid("Invalid Embedding Output partition '" + partition + "': choose all, train, validation or test");
                continue;
            }
            config.embedding_output = true;
            config.embedding_output_path = param("file_path", "exports/embeddings.parquet");
            config.embedding_output_partition = partition;
            config.embedding_output_metadata = param("include_metadata", "true") != "false";
        } else if (pair_score_output) {
            const std::string mode = param("score_mode", "distance");
            const std::string threshold_text = param("threshold", "0.5");
            const auto threshold = number(threshold_text);
            if (!threshold || (mode != "distance" && mode != "negative_distance" && mode != "cosine_similarity")) {
                invalid("Invalid Pair Score Output settings: score_mode '" + mode +
                        "' (distance, negative_distance or cosine_similarity), threshold '" + threshold_text +
                        "' (a number)");
                continue;
            }
            config.pair_score_output = true;
            config.pair_score_mode = mode;
            config.pair_score_threshold = *threshold;
        } else if (pair) {
            const std::string pairs = param(kPairsParameter, kPairsWithinBatch);
            const std::string compare = param(kCompareParameter, kCompareDistance);
            if ((pairs != kPairsWithinBatch && pairs != kPairsAll) ||
                (compare != kCompareDistance && compare != kCompareCosine)) {
                invalid("Invalid Pair Metrics settings: pairs '" + pairs + "' (batch or all), compare_by '" + compare +
                        "' (distance or cosine)");
                continue;
            }
            const bool cosine = compare == kCompareCosine;
            // Every pair of the part gives its own threshold; the typed one is not read.
            if (pairs == kPairsWithinBatch) {
                const std::string text = param("threshold", "0.5");
                const auto value = number(text);
                if (!value || *value < (cosine ? -1.0 : 0.0) || *value > (cosine ? 1.0 : 1.0e6)) {
                    invalid("Invalid Pair Metrics threshold '" + text + "': must be a number from " +
                            (cosine ? "-1 to 1, a cosine" : "0 to 1000000"));
                    continue;
                }
                config.pair_metric_threshold = *value;
            }
            config.pair_metrics = true;
            config.pair_every_pair = pairs == kPairsAll;
            config.pair_cosine = cosine;
            config.pair_metrics_node_id = node.id;
        } else {
            const std::string text = param("k", "10");
            const auto value = number(text);
            if (!value || *value < 1.0 || *value > 1000.0 || *value != std::floor(*value)) {
                invalid("Invalid Retrieval Metrics k '" + text + "': must be a whole number from 1 to 1000");
                continue;
            }
            config.retrieval_metrics = true;
            config.retrieval_k = static_cast<size_t>(*value);
        }
    }
}

void ExtractOptimizerConfiguration(const gui::MLNode& node,
                                   TrainingConfiguration& config) {
    config.optimizer_type = node.type;
    config.learning_rate = 0.001f;
    config.momentum = 0.0f;
    config.beta1 = 0.9f;
    config.beta2 = 0.999f;
    config.epsilon = 1e-8f;
    config.rmsprop_alpha = 0.99f;
    config.adadelta_rho = 0.9f;
    config.dense_options.clear();
    const auto dense = DenseOptimizerType(node.type);
    if (dense) config.learning_rate = std::stof(GetDenseOptimizerSpec(*dense).rate);
    config.weight_decay = 0.0f;
    config.nesterov = false;

    switch (node.type) {
        case gui::NodeType::SGD:
            config.learning_rate = 0.01f;
            config.momentum = 0.9f;
            break;
        case gui::NodeType::Adadelta:
            config.learning_rate = 1.0f;
            config.epsilon = 1e-6f;
            break;
        case gui::NodeType::LAMB:
            config.epsilon = 1e-6f;
            config.weight_decay = 0.01f;
            break;
        case gui::NodeType::AdamW:
            config.weight_decay = 0.01f;
            break;
        case gui::NodeType::Adagrad:
            config.learning_rate = 0.01f;
            config.epsilon = 1e-10f;
            break;
        case gui::NodeType::NAdam:
            config.learning_rate = 0.002f;
            break;
        default:
            break;
    }

    const auto parse = [&](const std::string& key, float& destination) {
        const auto it = node.parameters.find(key);
        if (it == node.parameters.end() || it->second.empty()) return;
        std::string error;
        const auto value = ParseOptimizerParameter(key, it->second, error);
        if (!value) {
            AddIssue(config, IssueLevel::Error, "Invalid optimizer parameter: " + error,
                     node.id, node.name, errors::Compiler::InvalidParameter);
            return;
        }
        destination = *value;
    };

    const auto canonical_lr = node.parameters.find("learning_rate");
    const auto legacy_lr = node.parameters.find("lr");
    const bool has_canonical_lr = canonical_lr != node.parameters.end() &&
                                  !canonical_lr->second.empty();
    const bool has_legacy_lr = legacy_lr != node.parameters.end() &&
                               !legacy_lr->second.empty();
    const std::string lr_key = has_canonical_lr ? "learning_rate"
                                                : (has_legacy_lr ? "lr"
                                                                 : "learning_rate");
    parse(lr_key, config.learning_rate);
    if (has_canonical_lr && has_legacy_lr &&
        canonical_lr->second != legacy_lr->second) {
        AddIssue(config, IssueLevel::Warning,
                 "Both learning_rate and legacy lr are present; "
                 "learning_rate is authoritative",
                 node.id, node.name, errors::Compiler::InvalidParameter);
    }

    // Training recipe shared by every optimizer node.
    const auto parse_choice = [&](const std::string& key, const std::vector<std::string>& allowed,
                                  std::string& destination) {
        const auto it = node.parameters.find(key);
        if (it == node.parameters.end() || it->second.empty()) return;
        if (std::find(allowed.begin(), allowed.end(), it->second) == allowed.end()) {
            std::string list;
            for (const auto& value : allowed) list += (list.empty() ? "" : ", ") + value;
            AddIssue(config, IssueLevel::Error,
                     "Invalid optimizer parameter '" + key + "': must be one of " + list,
                     node.id, node.name, errors::Compiler::InvalidParameter);
            return;
        }
        destination = it->second;
    };
    parse_choice("lr_schedule", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"},
                 config.lr_schedule);
    parse("warmup_ratio", config.warmup_ratio);
    parse("min_lr_ratio", config.min_lr_ratio);
    parse("grad_clip_norm", config.grad_clip_norm);

    if (dense) {
        DenseOptions options;
        for (const auto& field : GetDenseOptimizerSpec(*dense).fields) {
            float value = std::stof(field.initial);
            parse(field.key, value);
            options.emplace(field.key, value);
        }
        try {
            config.dense_options = ResolveDenseOptions(*dense, config.learning_rate, options);
        } catch (const std::invalid_argument& e) {
            AddIssue(config, IssueLevel::Error, e.what(), node.id, node.name,
                     errors::Compiler::InvalidParameter);
        }
        return;
    }

    switch (node.type) {
        case gui::NodeType::SGD:
            parse("momentum", config.momentum);
            parse("weight_decay", config.weight_decay);
            parse_choice("weight_decay_exclude", {"none", "norms_and_biases"}, config.weight_decay_exclude);
            if (const auto it = node.parameters.find("nesterov"); it != node.parameters.end() && !it->second.empty()) {
                if (it->second != "true" && it->second != "false") {
                    AddIssue(config, IssueLevel::Error, "Invalid optimizer parameter 'nesterov': must be true or false",
                             node.id, node.name, errors::Compiler::InvalidParameter);
                }
                config.nesterov = it->second == "true";
            }
            if (config.nesterov && !(config.momentum > 0.0f)) {
                AddIssue(config, IssueLevel::Error,
                         "Nesterov momentum looks ahead along the momentum: set momentum above 0 (0.9 is usual) "
                         "or turn Nesterov off",
                         node.id, node.name, errors::Compiler::InvalidParameter);
            }
            break;
        case gui::NodeType::Adam:
        case gui::NodeType::AdamW:
        case gui::NodeType::LAMB:
        case gui::NodeType::NAdam:
            parse("beta1", config.beta1);
            parse("beta2", config.beta2);
            parse("epsilon", config.epsilon);
            if (node.type == gui::NodeType::AdamW || node.type == gui::NodeType::LAMB)
                parse("weight_decay", config.weight_decay);
            if (node.type == gui::NodeType::AdamW) {
                if (AdamWDecayOverflows(config.learning_rate, config.weight_decay)) {
                    AddIssue(config, IssueLevel::Error,
                             "AdamW learning_rate times weight_decay exceeds Float32 range",
                             node.id, node.name, errors::Compiler::InvalidParameter);
                }
                parse_choice("weight_decay_exclude",
                             {"none", "norms_and_biases", "norms_biases_embeddings"},
                             config.weight_decay_exclude);
            }
            break;
        case gui::NodeType::RMSprop:
            parse("alpha", config.rmsprop_alpha);
            parse("epsilon", config.epsilon);
            parse("momentum", config.momentum);
            break;
        case gui::NodeType::Adadelta:
            parse("rho", config.adadelta_rho);
            parse("epsilon", config.epsilon);
            break;
        case gui::NodeType::Adagrad:
            parse("epsilon", config.epsilon);
            if (node.parameters.count("lr_decay")) {
                AddIssue(config, IssueLevel::Warning,
                         "Adagrad lr_decay is not supported by the backend and "
                         "will be ignored",
                         node.id, node.name,
                         errors::Compiler::UnsupportedTrainingNode);
            }
            break;
        default:
            break;
    }
}

bool ValidateTensorScalarMathParams(gui::NodeType type,
                                    const std::map<std::string, std::string>& params,
                                    std::string& error) {
    if (type == gui::NodeType::TensorPow) {
        float exponent = 2.0f;
        return ParseFloatParam(params, "exponent", 2.0f, exponent, error);
    }

    if (type == gui::NodeType::TensorClip) {
        float min_val = 0.0f;
        float max_val = 1.0f;
        if (!ParseFloatParam(params, "min", 0.0f, min_val, error) ||
            !ParseFloatParam(params, "max", 1.0f, max_val, error)) {
            return false;
        }
        if (min_val > max_val) {
            error = "TensorClip min must be <= max";
            return false;
        }
    }

    return true;
}

// Every loss node in `node_ids`, in node id order (TOFIX251 251.15): the
// order the losses run, show and save in.
std::vector<const gui::MLNode*> LossNodesInSet(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& node_ids) {
    std::vector<const gui::MLNode*> losses;
    for (const auto& node : nodes)
        if (IsLossNode(node) && node_ids.count(node.id) > 0) losses.push_back(&node);
    std::sort(losses.begin(), losses.end(),
              [](const gui::MLNode* a, const gui::MLNode* b) { return a->id < b->id; });
    return losses;
}

// The losses a run trains on: every loss the training Data Input reaches
// (`dataset_reachable`), else the graph's first loss, for the refusals that
// name it.
std::vector<const gui::MLNode*> TrainingLossNodes(const std::vector<gui::MLNode>& nodes,
                                                  const std::unordered_set<int>& dataset_reachable) {
    std::vector<const gui::MLNode*> losses = LossNodesInSet(nodes, dataset_reachable);
    if (losses.empty()) {
        const auto any = std::find_if(nodes.begin(), nodes.end(), [](const gui::MLNode& n) { return IsLossNode(n); });
        if (any != nodes.end()) losses.push_back(&*any);
    }
    return losses;
}

// The training path: what the Data Input reaches on the way to any of the
// losses. Empty without a Data Input (ContainsWhenFiltered then reads every
// node as on it).
std::unordered_set<int> TrainingPathIds(const gui::MLNode* dataset_node,
                                        const std::unordered_set<int>& dataset_reachable,
                                        const std::vector<const gui::MLNode*>& loss_nodes,
                                        const std::vector<gui::NodeLink>& links) {
    if (!dataset_node || loss_nodes.empty()) return {};
    std::vector<int> sinks;
    sinks.reserve(loss_nodes.size());
    for (const auto* loss : loss_nodes) sinks.push_back(loss->id);
    auto path = CollectAncestorsOf(sinks, BuildIncomingNodeMap(links));
    std::erase_if(path, [&](int id) { return !dataset_reachable.count(id); });
    return path;
}

// The label column a Data Input asks for: its label_column, a text Data
// Input's text_label_column when that is empty (its dialog's text Label
// column: without it a text graph trained with no label and read the Text
// Tokenizer's class column as a feature, TOFIX242 2.7c), and the Data
// Split's Label column over both (TOFIX178 S0-e: steps before the Split can
// make or rename the label). `reachable`: what the Data Input reaches.
std::string RequestedLabelColumn(const gui::MLNode& data_input, const std::vector<gui::MLNode>& nodes,
                                 const std::unordered_set<int>& reachable) {
    if (const auto* split = FindFirstReachableNodeOfType(nodes, reachable, gui::NodeType::DataSplit)) {
        auto label = DeclaredColumn(*split, "label_column");
        if (!label.empty()) return label;
    }
    return DataInputLabelColumn(data_input);
}

// The Event column (TOFIX269 269.1) beside the label: a time-to-event loss
// reads the label as the time and this column as the event. The Data
// Split's wins, as its Label column does.
std::string RequestedEventColumn(const gui::MLNode& data_input, const std::vector<gui::MLNode>& nodes,
                                 const std::unordered_set<int>& reachable) {
    return training_input::EventColumnOf(data_input,
                                         FindFirstReachableNodeOfType(nodes, reachable, gui::NodeType::DataSplit));
}

// Adds the column the Data Loader draws the rows by: how much a row counts, not
// something to learn from.
void KeepOutWeightColumn(const gui::MLNode* loader, const std::string& label, std::vector<std::string>& kept_out) {
    if (!loader) return;
    const auto drawn = loader->parameters.find(loader_keys::kWeightColumn);
    if (drawn != loader->parameters.end() && !drawn->second.empty() && drawn->second != label) KeepOutColumn(drawn->second, kept_out);
}

const gui::MLNode* FindFirstOptimizerNodeInSet(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& node_ids) {

    for (const auto& node : nodes) {
        if (IsSupportedOptimizerNodeType(node.type) &&
            node_ids.count(node.id) > 0) {
            return &node;
        }
    }
    return nullptr;
}

void ValidateSingleDatasetSourceForSelectedLoss(
    const std::vector<gui::MLNode>& nodes,
    const gui::MLNode* selected_loss,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) {

    if (!selected_loss) {
        return;
    }

    // A table into a step's parameter pin (Linear Projection's Matrix, Linear
    // Solve's b; TOFIX129 D9) is that step's parameters, not training rows:
    // the source behind it is not a second dataset source.
    std::vector<gui::NodeLink> row_links;
    for (const auto& link : links) {
        const gui::MLNode* target = FindNodeById(nodes, link.to_node);
        const char* parameter_pin = !target ? nullptr
            : target->type == gui::NodeType::LinearProjection ? "Matrix"
            : target->type == gui::NodeType::LinearSolve ? "b" : nullptr;
        const auto* pin = parameter_pin ? FindInputPinByName(*target, parameter_pin) : nullptr;
        if (!(pin && link.to_pin == pin->id)) row_links.push_back(link);
    }
    const auto loss_ancestors = CollectAncestorNodeIds(selected_loss->id, row_links);
    std::vector<const gui::MLNode*> selected_sources;
    for (const auto& node : nodes) {
        if (!IsDatasetSourceType(node.type) ||
            loss_ancestors.count(node.id) == 0) {
            continue;
        }

        bool saw_selected_path_route = false;
        bool all_routes_are_evaluation_inputs = true;
        for (const auto& link : links) {
            if (link.from_node != node.id ||
                loss_ancestors.count(link.to_node) == 0) {
                continue;
            }
            saw_selected_path_route = true;

            const gui::MLNode* target = FindNodeById(nodes, link.to_node);
            if (!target || target->type != gui::NodeType::DataSplit) {
                all_routes_are_evaluation_inputs = false;
                break;
            }
            const auto* validation_pin =
                FindInputPinByName(*target, "Validation Dataset");
            const auto* test_pin = FindInputPinByName(*target, "Test Dataset");
            const bool is_evaluation_input =
                (validation_pin && link.to_pin == validation_pin->id) ||
                (test_pin && link.to_pin == test_pin->id);
            if (!is_evaluation_input) {
                all_routes_are_evaluation_inputs = false;
                break;
            }
        }
        const bool topology_assigned_evaluation_role =
            saw_selected_path_route && all_routes_are_evaluation_inputs;

        // Dev/Test sources routed through their named Data Split inputs are
        // evaluation roles, not additional model inputs. Any other route still
        // counts as a source on the selected training path and fails below.
        if (!topology_assigned_evaluation_role) {
            selected_sources.push_back(&node);
        }
    }

    if (selected_sources.size() <= 1) {
        return;
    }

    std::ostringstream names;
    for (size_t i = 0; i < selected_sources.size(); ++i) {
        if (i > 0) {
            names << ", ";
        }
        names << "'" << selected_sources[i]->name << "'";
    }

    AddIssue(
        config,
        IssueLevel::Error,
        "This model reads from " + std::to_string(selected_sources.size()) + " Data Inputs (" + names.str() +
            ", into loss '" + selected_loss->name +
            "'). Rows of two files are not joined: give several inputs from one Data Input (a paired speech set "
            "has one pin per part).",
        selected_loss->id,
        selected_loss->name);
}

// A loss node as the objective reads it (TOFIX251 251.15): its settings,
// weight and pins. The target part, the prediction's width, whether its
// targets are numbers and the label are set as Compile learns them.
CompiledLoss CompiledLossOf(const gui::MLNode& node) {
    CompiledLoss loss;
    loss.node_id = node.id;
    loss.type = node.type;
    loss.params = node.parameters;
    loss.weight = LossWeightOf(node.parameters).value_or(1.0f);
    if (const gui::NodePin* predictions = LossPredictionsPin(node)) loss.prediction_pin_id = predictions->id;
    loss.continuous = node.type == gui::NodeType::MSELoss || node.type == gui::NodeType::L1Loss ||
                      node.type == gui::NodeType::SmoothL1Loss || node.type == gui::NodeType::HuberLoss;
    if (IsExtensionLossNode(node)) {
        if (const auto descriptor = ExtensionNodeRegistry::Instance().Find(node.extension_type_id)) {
            loss.extension_type_id = node.extension_type_id;
            loss.extension_version = descriptor->version;
            loss.extension_name = descriptor->metadata.name;
            loss.continuous = descriptor->loss_target == ExtensionLossTarget::Continuous;
        }
    }
    return loss;
}

// The parameters of one loss node that it does not read, and its Targets
// setting: every loss of the graph, each on its own node.
void ValidateLossParameters(const gui::MLNode& loss_node, const CompiledLoss& loss, TrainingConfiguration& config) {
    if (IsBuiltInLossNodeType(loss_node.type) && !LossWeightOf(loss_node.parameters)) {
        AddIssue(config, IssueLevel::Error,
                 "Weight must be a number above 0 (it multiplies this loss in the total)", loss_node.id,
                 loss_node.name, errors::Compiler::InvalidParameter);
    }
    const auto unsupported_sample_weight_params = PresentUnsupportedParameters(
        loss_node.parameters,
        {"sample_weight", "sample_weights"},
        true);
    if (!unsupported_sample_weight_params.empty()) {
        AddIssue(
            config,
            IssueLevel::Warning,
            "Sample-weight loss parameters are present but not "
            "implemented for graph training and will be ignored: " +
                JoinNames(unsupported_sample_weight_params) + ".",
            loss_node.id,
            loss_node.name);
    }
    if (loss_node.type != gui::NodeType::CrossEntropyLoss) {
        std::vector<const char*> cross_entropy_only = {
            "weight", "class_weight", "class_weights", "weights"};
        if (loss_node.type != gui::NodeType::BCEWithLogits) {
            cross_entropy_only.push_back("label_smoothing");
        }
        const auto class_weight_params = PresentUnsupportedParameters(
            loss_node.parameters, cross_entropy_only, true);
        if (!class_weight_params.empty()) {
            AddIssue(
                config,
                IssueLevel::Warning,
                "CrossEntropy loss parameters are supported only on "
                "CrossEntropyLoss and will be ignored here: " +
                    JoinNames(class_weight_params) + ".",
                loss_node.id,
                loss_node.name);
        }
    }
    // Targets log(1 + target) (TOFIX251 251.14, ruling Q4): the durations
    // only (a paired set's durations part, or a Monotonic Alignment's
    // Durations, 251.16a), which inference inverts. The audio after Normalize has values
    // below -1, where it is not a number; a table's labels would need the
    // inverse in Run Test and in inference.
    if (const auto targets = loss_node.parameters.find(kLossTargetsParameter);
        LossReadsTargetLengths(loss_node.type) && targets != loss_node.parameters.end() &&
        !targets->second.empty() && targets->second != "as_is") {
        if (targets->second != kLossTargetsLog1p) {
            AddIssue(config, IssueLevel::Error,
                     "'" + loss_node.name + "' has Targets '" + targets->second +
                         "': choose as_is (as they are) or log1p (log(1 + target))",
                     loss_node.id, loss_node.name, errors::Compiler::InvalidParameter);
        } else if (!config.LearnsDurations(loss)) {
            AddIssue(config, IssueLevel::Error,
                     "'" + loss_node.name + "' takes log(1 + target) of a paired speech set's durations only, "
                     "and its target is " +
                         (!loss.target_part.empty() ? "the " + loss.target_part + " part"
                          : loss.target_made_by     ? "the " + loss.target_made_by.part + " per character"
                                                    : std::string("the dataset's labels")) +
                         ": set Targets to as they are",
                     loss_node.id, loss_node.name, errors::Compiler::InvalidParameter);
        }
    }
    if (loss_node.type != gui::NodeType::BCEWithLogits) {
        const auto pos_weight_params = PresentUnsupportedParameters(
            loss_node.parameters,
            {"pos_weight"},
            true);
        if (!pos_weight_params.empty()) {
            AddIssue(
                config,
                IssueLevel::Warning,
                "pos_weight is supported only on BCEWithLogits and "
                "will be ignored here.",
                loss_node.id,
                loss_node.name);
        }
    }
}

// Each loss's label (TOFIX251 251.15, Q8): its node's name, then the named
// part its targets read ("L1 Loss \xC2\xB7 audio"); two that read alike get
// their node numbers ("MSE Loss (#15)").
void LabelLosses(const std::vector<const gui::MLNode*>& loss_nodes, TrainingConfiguration& config) {
    for (size_t i = 0; i < config.losses.size() && i < loss_nodes.size(); ++i) {
        CompiledLoss& loss = config.losses[i];
        const std::string& part = loss.TargetPart();
        loss.label = loss_nodes[i]->name + (part.empty() ? std::string() : " \xC2\xB7 " + part);
    }
    std::map<std::string, int> uses;
    for (const auto& loss : config.losses) ++uses[loss.label];
    for (auto& loss : config.losses)
        if (uses[loss.label] > 1) loss.label += " (#" + std::to_string(loss.node_id) + ")";
}

// The first loss that compares pairs (TOFIX222); null: none does.
const gui::MLNode* LossThatComparesPairs(const std::vector<const gui::MLNode*>& loss_nodes) {
    for (const gui::MLNode* loss : loss_nodes)
        if (LossComparesPairs(loss->type)) return loss;
    return nullptr;
}

// What a graph with several losses cannot train (TOFIX251 251.15), each by
// name: an extension loss (no weight), a metric-learning loss or a Preference
// Loss beside another; two losses on one prediction; a loss that does not reach the
// optimizer; gradient accumulation (ruling Q7); token batches; losses on the
// labels that would read them two ways, or at two widths. A loss that compares
// pairs beside any other is said once, and nothing else of the losses. A
// last op a loss applies itself is not left out of a model with several
// heads (CheckLossPredictionForm's Info becomes an Error there).
void ValidateSeveralLosses(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                           const std::vector<const gui::MLNode*>& loss_nodes, const gui::MLNode* optimizer_node,
                           bool reads_labels_continuous, TrainingConfiguration& config) {
    if (loss_nodes.size() < 2 || config.losses.size() != loss_nodes.size()) return;
    const auto quoted = [](const std::string& name) { return "'" + name + "'"; };
    std::string names;
    for (const gui::MLNode* loss : loss_nodes) names += (names.empty() ? "" : ", ") + quoted(loss->name);

    if (const gui::MLNode* alone = LossThatComparesPairs(loss_nodes)) {
        AddIssue(config, IssueLevel::Error,
                 quoted(alone->name) + " trains alone in this version: it judges the run by search, which a second loss "
                 "has no part in",
                 alone->id, alone->name, errors::Compiler::UnsupportedTrainingNode);
        return;
    }

    for (const gui::MLNode* loss : loss_nodes) {
        if (IsExtensionLossNode(*loss)) {
            AddIssue(config, IssueLevel::Error,
                     quoted(loss->name) + " is an extension loss, which has no weight: a graph with several losses "
                     "takes built-in losses",
                     loss->id, loss->name, errors::Compiler::UnsupportedTrainingNode);
        } else if (IsMetricLearningLossType(loss->type)) {
            AddIssue(config, IssueLevel::Error,
                     quoted(loss->name) + " trains on stacked pairs or triplets: it trains alone", loss->id,
                     loss->name, errors::Compiler::UnsupportedTrainingNode);
        } else if (loss->type == gui::NodeType::PreferencePairLoss) {
            AddIssue(config, IssueLevel::Error,
                     quoted(loss->name) + " trains on pairs of a chosen and a rejected answer: it trains alone",
                     loss->id, loss->name, errors::Compiler::UnsupportedTrainingNode);
        }
    }

    // Each loss on its own prediction pin. A cleaned sound is one prediction
    // that several losses judge, against the same clean clips (251.21d).
    std::map<int, size_t> by_prediction;  // the output pin feeding a Predictions pin -> its loss
    for (size_t i = 0; i < loss_nodes.size(); ++i) {
        const gui::MLNode* loss = loss_nodes[i];
        const gui::NodePin* predictions = LossPredictionsPin(*loss);
        if (!predictions) continue;
        for (const auto& link : links) {
            if (link.to_node != loss->id || link.to_pin != predictions->id) continue;
            const auto [first, inserted] = by_prediction.emplace(link.from_pin, i);
            if (inserted || (config.losses[first->second].target_part == kCleanPart &&
                             config.losses[i].target_part == kCleanPart))
                continue;
            const gui::MLNode* source = FindNodeById(nodes, link.from_node);
            std::string pin_name = "output";
            if (source)
                for (const auto& pin : source->outputs)
                    if (pin.id == link.from_pin) pin_name = pin.name;
            AddIssue(config, IssueLevel::Error,
                     quoted(loss_nodes[first->second]->name) + " and " + quoted(loss->name) + " read the same prediction (" +
                         (source ? quoted(source->name) + " " : std::string()) + pin_name +
                         "): give each loss its own prediction pin",
                     loss->id, loss->name, errors::Compiler::InvalidConnectivity);
        }
    }

    // Every loss into the optimizer, whose Loss pin takes each of them.
    if (optimizer_node) {
        for (const gui::MLNode* loss : loss_nodes) {
            if (CollectReachableNodeIds(loss->id, links).count(optimizer_node->id) > 0) continue;
            AddIssue(config, IssueLevel::Error,
                     quoted(loss->name) + " does not reach the optimizer " + quoted(optimizer_node->name) +
                         ": link its Loss output to the optimizer's Loss pin, which takes every loss",
                     loss->id, loss->name, errors::Compiler::InvalidConnectivity);
        }
    }

    // Ruling Q7: a window weighs its batches by one loss's count.
    if (config.grad_accum_steps > 1) {
        const gui::MLNode* loader = nullptr;
        for (const auto& node : nodes)
            if (node.type == gui::NodeType::DataLoader && !loader) loader = &node;
        AddIssue(config, IssueLevel::Error,
                 "Gradient accumulation sums batches by one loss's count, and this graph trains " +
                     std::to_string(loss_nodes.size()) + " losses (" + names + "): set the Data Loader's " +
                     training_contract::kGradientAccumulationStepsKey + " to 1",
                 loader ? loader->id : loss_nodes.front()->id, loader ? loader->name : loss_nodes.front()->name,
                 errors::Compiler::InvalidParameter);
    }

    // Token tagging and language models read one target per token from one loss.
    if (config.sequence_batch.enabled) {
        AddIssue(config, IssueLevel::Error,
                 "Token tagging and language models train one loss, and this graph has " +
                     std::to_string(loss_nodes.size()) + " (" + names + ")",
                 loss_nodes[1]->id, loss_nodes[1]->name, errors::Compiler::UnsupportedTrainingNode);
    }

    // The labels are read one way per run (the first loss's).
    const CompiledLoss* first_on_labels = nullptr;
    bool first_continuous = false;
    for (size_t i = 0; i < config.losses.size(); ++i) {
        const CompiledLoss& loss = config.losses[i];
        if (!loss.target_part.empty() || loss.target_made_by || IsExtensionLossNode(*loss_nodes[i])) continue;
        const bool continuous = i == 0 ? reads_labels_continuous : loss.continuous;
        if (!first_on_labels) {
            first_on_labels = &loss;
            first_continuous = continuous;
            continue;
        }
        const bool kind_differs = continuous != first_continuous ||
                                  (!continuous && loss.type != first_on_labels->type);
        if (kind_differs) {
            AddIssue(config, IssueLevel::Error,
                     quoted(loss_nodes[i]->name) + " and " +
                         quoted(FindNodeById(nodes, first_on_labels->node_id)->name) +
                         " both read the labels, which a run reads one way: give them the same kind of loss "
                         "(regression losses, or the same class loss)",
                     loss_nodes[i]->id, loss_nodes[i]->name, errors::Compiler::LabelOutputShapeMismatch);
        } else if (loss.output_size > 0 && first_on_labels->output_size > 0 &&
                   loss.output_size != first_on_labels->output_size) {
            AddIssue(config, IssueLevel::Error,
                     "The prediction of " + quoted(loss_nodes[i]->name) + " gives " +
                         std::to_string(loss.output_size) + " values a row, and that of " +
                         quoted(FindNodeById(nodes, first_on_labels->node_id)->name) + " gives " +
                         std::to_string(first_on_labels->output_size) +
                         " for the same labels: give both the labels' width",
                     loss_nodes[i]->id, loss_nodes[i]->name, errors::Compiler::LabelOutputShapeMismatch);
        }
    }
}

// A loss linked to the training optimizer that the Data Input does not reach
// (TOFIX251 251.15) would not train: refused by name, not left out.
void ValidateLossesOnDataInput(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                               const gui::MLNode* dataset_node, const std::vector<const gui::MLNode*>& loss_nodes,
                               const gui::MLNode* optimizer_node, TrainingConfiguration& config) {
    if (!dataset_node || !optimizer_node) return;
    for (const auto& node : nodes) {
        if (!IsLossNode(node) ||
            std::find(loss_nodes.begin(), loss_nodes.end(), &node) != loss_nodes.end() ||
            CollectReachableNodeIds(node.id, links).count(optimizer_node->id) == 0)
            continue;
        AddIssue(config, IssueLevel::Error,
                 "'" + node.name + "' is linked to the optimizer '" + optimizer_node->name + "', and '" +
                     dataset_node->name + "' does not reach it: every loss of a graph trains on its one Data Input",
                 node.id, node.name, errors::Compiler::InvalidConnectivity);
    }
}

// Training steps one optimizer (TOFIX222): another that a training loss is
// linked to would be left out without a word. One with nothing linked to it
// is refused by the required-input check.
void ValidateOneOptimizer(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                          const std::vector<const gui::MLNode*>& loss_nodes, const gui::MLNode* optimizer_node,
                          TrainingConfiguration& config) {
    if (!optimizer_node) return;
    std::unordered_set<int> after_losses;
    for (const gui::MLNode* loss : loss_nodes) after_losses.merge(CollectReachableNodeIds(loss->id, links));
    for (const auto& node : nodes) {
        if (node.id == optimizer_node->id || !IsSupportedOptimizerNodeType(node.type) ||
            after_losses.count(node.id) == 0)
            continue;
        AddIssue(config, IssueLevel::Error,
                 "'" + node.name + "' is a second optimizer on this graph's losses, and a run steps one ('" +
                     optimizer_node->name + "'): remove '" + node.name + "', and link every loss to '" +
                     optimizer_node->name + "'",
                 node.id, node.name, errors::Compiler::UnsupportedTrainingNode);
    }
}

// A set of recordings with their texts leaves by its Data Loader's saved pins
// (TOFIX251 251.13b, TOFIX222): one that still has Data and Labels is refused
// by name, on the Data Loader, in the words of its Properties note
// (DataLoaderPartsMismatch). The editor gives an unwired one its pins; a
// headless graph is never synced. `run_loader`: the Data Loader the run batches
// by (null: none); `field_node`: the one that gives the parts (null: none).
void ValidateDataLoaderParts(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                             const gui::MLNode* dataset_node, const gui::MLNode* run_loader,
                             const gui::MLNode* field_node, TrainingConfiguration& config) {
    const auto quoted = [](const gui::MLNode& node) { return "'" + node.name + "'"; };
    // C5: the parts leave by a Data Loader, and none is reached.
    if (dataset_node && gui::IsPairedSpeechDataInput(*dataset_node) && !run_loader)
        AddIssue(config, IssueLevel::Error,
                 quoted(*dataset_node) + " is paired speech, and no Data Loader reaches it: its parts leave by a Data "
                                         "Loader. Link it to a Data Split and then a Data Loader, or straight to a "
                                         "Data Loader",
                 dataset_node->id, dataset_node->name, errors::Compiler::InvalidConnectivity);
    std::unordered_set<int> linked_outputs;
    for (const auto& link : links) linked_outputs.insert(link.from_pin);
    for (const auto& loader : nodes) {
        if (loader.type != gui::NodeType::DataLoader) continue;
        const bool wired = std::any_of(loader.outputs.begin(), loader.outputs.end(),
                                       [&](const gui::NodePin& pin) { return linked_outputs.count(pin.id) > 0; });
        const gui::MLNode* source = gui::DataInputUpstreamOf(loader, nodes, links);
        if (std::string words = gui::DataLoaderPartsMismatch(loader, nodes, links); !words.empty()) {
            AddIssue(config, IssueLevel::Error, std::move(words), loader.id, loader.name,
                     errors::Compiler::InvalidConnectivity);
        } else if (source && field_node && &loader != field_node && source == dataset_node && wired) {
            AddIssue(config, IssueLevel::Error,
                     quoted(loader) + " gives the parts of " + quoted(*source) + " too, and the run batches by " +
                         quoted(*field_node) + ": read the parts from one Data Loader",
                     loader.id, loader.name, errors::Compiler::InvalidConnectivity);
        }
    }
}

bool ContainsWhenFiltered(
    const std::unordered_set<int>& node_ids,
    int node_id) {

    return node_ids.empty() || node_ids.count(node_id) > 0;
}

// A data step whose output columns are the numbers a model reads of a text.
bool MakesNumbersOfText(gui::NodeType type) {
    return type == gui::NodeType::TextTokenizer || type == gui::NodeType::TFIDFVectorizer ||
           type == gui::NodeType::CountVectorizer || type == gui::NodeType::WordEmbeddings;
}

// A table whose training path runs a Text Tokenizer is a text graph: the
// tokenizer decides what the model sees, so the Data Input's category (a
// JSON Lines or CSV table with a text column, and for supervised windows a
// response column too) must not make the compiler refuse the tokenizer or
// size the input as a feature table. Found by fine-tuning on prompt and
// response rows read straight from JSON Lines (CyxScout gap 10).
bool TableTokenizedOnTrainingPath(PreprocessingDomain domain,
                                  const std::vector<gui::MLNode>& nodes,
                                  const std::unordered_set<int>& training_path_ids) {
    if (domain != PreprocessingDomain::Tabular) return false;
    return std::any_of(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
        return node.type == gui::NodeType::TextTokenizer &&
               ContainsWhenFiltered(training_path_ids, node.id);
    });
}

// No Spectrogram, Mel Spectrogram or MFCC on the training path (TOFIX251
// 251.10d): the model reads the raw waveform, [samples, 1] for clips of the
// loaded set's length (in Whole clip mode the longest recording's), so the
// layers' shapes and the memory estimate see the real step count. The samples
// are not known until the set is loaded (ApplyAudioStepWidth).
void ApplyAudioWaveformShape(const std::vector<gui::MLNode>& nodes, const std::unordered_set<int>& training_path_ids,
                             GraphCompiler::Purpose purpose, TrainingConfiguration& config) {
    if (config.preprocessing_domain != PreprocessingDomain::Audio) return;
    for (const auto& node : nodes)
        if (IsAudioFeatureNode(node.type) && ContainsWhenFiltered(training_path_ids, node.id)) return;
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    if (!clips) return ApplyAudioStepWidth(purpose, config);
    config.audio_preprocessing.clip_mode = clips->clip_mode;
    const AudioFeatureShape shape = AudioFeatureShapeOf(config.audio_preprocessing, clips->sample_rate, clips->samples);
    if (shape.error.empty()) ApplyAudioInputShape(shape, config);
}

// Whether `pin` (a part's pin) leads to `link`'s source, upstream through any
// nodes.
bool ComesFromPin(const gui::NodeLink* link, int pin, const std::vector<gui::NodeLink>& links) {
    if (!link || pin < 0) return false;
    if (link->from_pin == pin) return true;
    std::queue<int> queue;
    std::unordered_set<int> seen;
    queue.push(link->from_node);
    while (!queue.empty()) {
        const int at = queue.front();
        queue.pop();
        if (!seen.insert(at).second) continue;
        for (const auto& in : links) {
            if (in.to_node != at) continue;
            if (in.from_pin == pin) return true;
            queue.push(in.from_node);
        }
    }
    return false;
}

// Whether `durations` counts the frames of the Data Loader's text: its Number
// list, or a Monotonic Alignment whose Means come from its Text pin.
bool DurationsOfTheText(const gui::NodeLink& durations, const std::vector<gui::MLNode>& nodes,
                        const std::vector<gui::NodeLink>& links, const TrainingConfiguration& config) {
    const CompiledFieldPin* text = config.FieldOfType(kTextType);
    const CompiledFieldPin* part = config.FieldOfType(kNumberListType);
    if (ComesFromPin(&durations, part ? part->pin_id : -1, links)) return true;
    const gui::MLNode* aligner = FindNodeById(nodes, durations.from_node);
    return aligner && aligner->type == gui::NodeType::MonotonicAlignment &&
           ComesFromPin(LinkInto(*aligner, 0, links), text ? text->pin_id : -1, links);
}

// Whether the column the pin `part` reads holds two different values.
bool HasSeveralValues(const TrainingConfiguration& config, const std::string& part) {
    const auto& pins = config.loader_pins.pins;
    const auto pin = std::find_if(pins.begin(), pins.end(), [&part](const DataPin& one) { return one.name == part; });
    const auto dataset = pin == pins.end() || pin->columns.empty() ? nullptr : GraphArrowDataset(config.dataset_name);
    const auto table = dataset ? dataset->GetArrowTable() : nullptr;
    const auto column = table ? table->GetColumnByName(pin->columns.front()) : nullptr;
    if (!column || column->length() == 0) return false;
    const auto first = column->GetScalar(0);
    for (int64_t row = 1; first.ok() && row < column->length(); ++row) {
        const auto value = column->GetScalar(row);
        if (value.ok() && !(*value)->Equals(**first)) return true;
    }
    return false;
}

// The column whose rows stay in one part of the split (training_input::GroupColumnOf),
// for the split of a table. Other data says why it cannot be kept so.
void BindGroupColumn(const gui::MLNode& data_input, const gui::MLNode* split, const std::string& label, const arrow::Schema* schema,
                     TrainingConfiguration& config) {
    const std::string chosen = split ? DeclaredColumn(*split, kSplitGroupColumnParameter) : std::string();
    const std::string column = training_input::GroupColumnOf(data_input, split);
    // Nothing is divided, or the sentences are what is divided.
    if (column.empty() || config.dataset_roles.policy.method == PartitionSplitMethod::None ||
        (config.sequence_batch.enabled && column == config.sequence_batch.sentence_id_column))
        return;
    const gui::MLNode& at = chosen.empty() ? data_input : *split;
    const std::string head = chosen.empty() ? "'" + column + "' has the use Group on '" + data_input.name + "'"
                                            : "'" + split->name + "' keeps the rows of one '" + column + "' together";
    const std::string undo = chosen.empty() ? "give it another use" : "clear Keep together";
    const auto say = [&](IssueLevel level, const std::string& words) {
        AddIssue(config, level, head + ", " + words, at.id, at.name, errors::Data::InvalidSplit);
    };
    const char* const why = config.is_time_series           ? "and the rows of a time series are divided in time order"
                            : config.sequence_batch.enabled ? "and token sequences are divided one by one"
                            : GraphAudioClipsOf(config.dataset_name) ? "and the rows of these recordings are kept together by the group column of the Data Input (choose it there)"
                            : GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Image) ||
                                    GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Audio) ||
                                    GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Text)
                                ? "and this data is divided by its files, which have no such column"
                                : nullptr;
    if (why) {
        // The use keeps the column out of the inputs all the same.
        say(chosen.empty() ? IssueLevel::Warning : IssueLevel::Error,
            std::string(why) + (chosen.empty() ? ": rows of one value can be in two parts" : ": " + undo));
        return;
    }
    if (chosen.empty()) {
        std::vector<std::string> both;
        for (const auto& [name, role] : RoleKeptOutColumns(data_input, DataInputLabelColumn(data_input), nullptr))
            if (role == "group") both.push_back(name);
        if (both.size() > 1)
            AddIssue(config, IssueLevel::Error,
                     "The columns '" + both[0] + "' and '" + both[1] + "' of '" + data_input.name + "' both have the use Group, and the split "
                     "keeps the rows of one column's values together: give one of them another use",
                     data_input.id, data_input.name, errors::Data::InvalidSplit);
    }
    if (column == label) {
        say(IssueLevel::Error, "which is the Label column: a class would be in one part only. Set the Data Split's Parts are made of to Whole classes "
                               "if that is meant, else " + undo);
        return;
    }
    // A step before the Data Split can make a column that it names.
    if (schema && !config.training_data_needs_pipeline_run && schema->GetFieldIndex(column) < 0) {
        say(IssueLevel::Error, "and the data has no column '" + column + "': choose another, or " + undo);
        return;
    }
    if (chosen.empty())
        say(IssueLevel::Info, "so the split keeps the rows of each of its values in one part (an earlier version divided them row by row): " + undo +
                                  " to divide the rows freely");
    SetSplitGroupColumn(config.dataset_roles, column);
}

// An aligner finds how long each character lasts (TOFIX251 251.16a, ruling Q1);
// a wired list of numbers that counts the sound's steps gives it already.
void CheckCountedLists(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config) {
    const auto& loader = config.loader_pins;
    for (size_t i = 0; i < loader.pins.size(); ++i) {
        const DataPin& pin = loader.pins[i];
        const auto reading = pin.columns.empty() ? loader.readings.end() : loader.readings.find(pin.columns.front());
        if (pin.type != kNumberListType || config.fields[i].role == FieldRole::Unwired || reading == loader.readings.end()) continue;
        const auto counted = reading->second.find(kCountedInReading);
        if (counted == reading->second.end() || counted->second.empty()) continue;
        for (const auto& node : nodes)
            if (node.type == gui::NodeType::MonotonicAlignment)
                AddIssue(config, IssueLevel::Error,
                         "Monotonic Alignment '" + node.name + "' finds the durations, and the pin '" + pin.name + "' reads them from the column '" +
                             pin.columns.front() + "': unwire the pin and wire the node's Durations in its place, or remove the Monotonic Alignment node.",
                         node.id, node.name, errors::Compiler::InvalidConnectivity);
    }
}

std::vector<std::string> ParseOrderedColumnList(const std::string& value) {
    return ParseColumnList(value);
}

std::vector<std::string> ExpectedTargetColumns(
    const TargetContract& target) {
    std::vector<std::string> columns;
    if (target.primary_column.empty() || target.width == 0) return columns;
    columns.reserve(target.width);
    columns.push_back(target.primary_column);
    for (size_t i = 1; i < target.width; ++i) {
        columns.push_back(target.primary_column + "_" + std::to_string(i));
    }
    return columns;
}

void ExtractRegressionTargetTransform(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& training_path_ids,
    TrainingConfiguration& config) {
    const gui::MLNode* selected = nullptr;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::StandardScaler ||
            !ContainsWhenFiltered(training_path_ids, node.id)) {
            continue;
        }
        const auto role = node.parameters.find("transform_role");
        const std::string role_value = role == node.parameters.end()
            ? "features"
            : ToLowerAscii(TrimAscii(role->second));
        if (role_value != "regression_target") continue;
        if (selected) {
            AddIssue(config, IssueLevel::Error,
                     "Only one Standard Scaler may declare the regression "
                     "target transform on the selected training path.",
                     node.id, node.name,
                     errors::Compiler::GenericIssue);
            return;
        }
        selected = &node;
    }

    if (!selected) return;
    auto& contract = config.regression_target_transform;
    contract.enabled = true;
    contract.node_id = selected->id;
    contract.node_name = selected->name;
    contract.operator_name = "StandardScaler";

    if (config.target.value_kind != TargetValueKind::Continuous ||
        !config.target.IsResolved()) {
        AddIssue(config, IssueLevel::Error,
                 "Regression target scaling requires a resolved continuous "
                 "target contract.",
                 selected->id, selected->name,
                 errors::Data::RequiredLabelColumnMissing);
        return;
    }

    const auto expected = ExpectedTargetColumns(config.target);
    const auto columns_it = selected->parameters.find("columns");
    const auto configured = ParseOrderedColumnList(
        columns_it == selected->parameters.end() ? "" : columns_it->second);
    if (configured != expected) {
        AddIssue(config, IssueLevel::Error,
                 "Regression target scaler Columns must exactly match the "
                 "ordered target contract: " + JoinNames(expected) + ".",
                 selected->id, selected->name,
                 errors::Compiler::LabelOutputShapeMismatch);
        return;
    }

    const auto mode = selected->parameters.find("operation_mode");
    if (mode == selected->parameters.end() ||
        ToLowerAscii(TrimAscii(mode->second)) != "transform_only") {
        AddIssue(config, IssueLevel::Error,
                 "Regression target scaling must use Transform Only with "
                 "statistics fitted on Train data.",
                 selected->id, selected->name,
                 errors::Data::ColumnTypeMismatch);
        return;
    }
    // Training reads the target's scale from a file before any step runs;
    // a State link exists only in a run of the steps (TOFIX253).
    if (StateInputLinked(*selected, links)) {
        AddIssue(config, IssueLevel::Error,
                 "Regression target scaling reads its fitted values from a "
                 "state file: unlink the State and pick the Train state file.",
                 selected->id, selected->name,
                 errors::Data::ColumnTypeMismatch);
        return;
    }
    const auto path = selected->parameters.find("state_path");
    contract.state_path = path == selected->parameters.end()
        ? ""
        : TrimAscii(path->second);
    if (contract.state_path.empty()) {
        AddIssue(config, IssueLevel::Error,
                 "Regression target scaling requires the fitted Train state "
                 "artifact path.",
                 selected->id, selected->name,
                 errors::Data::ColumnTypeMismatch);
        return;
    }

    const auto label = selected->parameters.find("label_col");
    const auto excluded = selected->parameters.find("exclude_columns");
    if ((label != selected->parameters.end() &&
         !TrimAscii(label->second).empty()) ||
        (excluded != selected->parameters.end() &&
         !TrimAscii(excluded->second).empty())) {
        AddIssue(config, IssueLevel::Error,
                 "Regression target scaler must not exclude target columns; "
                 "leave Label column and Additional exclusions empty.",
                 selected->id, selected->name,
                 errors::Compiler::LabelOutputShapeMismatch);
        return;
    }

    contract.target_columns = expected;
    AddIssue(config, IssueLevel::Info,
             "Regression target scaling is declared from Train-fitted state; "
             "loss remains in transformed space while MAE/RMSE are restored "
             "to original target units.",
             selected->id, selected->name);
}

bool HasConnectedInputAfterFirst(const gui::MLNode& node,
                                 const std::vector<gui::NodeLink>& links) {
    if (node.inputs.size() <= 1) {
        return false;
    }
    std::unordered_set<int> connected_input_pins;
    connected_input_pins.reserve(links.size());
    for (const auto& link : links) {
        connected_input_pins.insert(link.to_pin);
    }
    for (size_t i = 1; i < node.inputs.size(); ++i) {
        if (connected_input_pins.count(node.inputs[i].id) > 0) {
            return true;
        }
    }
    return false;
}

bool CheckedMultiplySize(size_t lhs, size_t rhs, size_t& out) {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}


size_t ShapeElementCount(const std::vector<size_t>& shape) {
    size_t count = 1;
    for (size_t dim : shape) {
        size_t next = 0;
        if (!CheckedMultiplySize(count, dim, next)) {
            throw std::overflow_error("shape element count overflow");
        }
        count = next;
    }
    return count;
}

bool ResolveReshapeTargetShape(const std::map<std::string, std::string>& params,
                               const std::vector<size_t>& input_shape,
                               std::vector<size_t>& target_shape,
                               std::string& error) {
    auto it = params.find("shape");
    if (it == params.end() || it->second.empty()) {
        error = "Reshape/View requires a non-empty shape parameter";
        return false;
    }
    std::string shape_str = it->second;
    shape_str.erase(std::remove(shape_str.begin(), shape_str.end(), '['), shape_str.end());
    shape_str.erase(std::remove(shape_str.begin(), shape_str.end(), ']'), shape_str.end());
    shape_str.erase(std::remove(shape_str.begin(), shape_str.end(), ' '), shape_str.end());

    std::vector<int64_t> dims;
    std::stringstream ss(shape_str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            error = "Reshape/View shape contains an empty dimension";
            return false;
        }
        try {
            dims.push_back(std::stoll(token));
        } catch (...) {
            error = "Reshape/View shape contains a non-integer dimension";
            return false;
        }
    }

    if (dims.empty()) {
        error = "Reshape/View requires at least one target dimension";
        return false;
    }

    int infer_index = -1;
    size_t known_product = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t dim = dims[i];
        if (dim == -1) {
            if (infer_index != -1) {
                error = "Reshape/View allows at most one -1 inferred dimension";
                return false;
            }
            infer_index = static_cast<int>(i);
            continue;
        }
        if (dim <= 0) {
            error = "Reshape/View dimensions must be positive, except one optional -1";
            return false;
        }
        size_t next = 0;
        if (!CheckedMultiplySize(known_product, static_cast<size_t>(dim), next)) {
            error = "Reshape/View target shape product overflows";
            return false;
        }
        known_product = next;
    }

    // Before the data is loaded the input is unknown: a full target shape is
    // still the output (the element count is checked once the data comes);
    // a -1 needs the input.
    if (input_shape.empty()) {
        if (infer_index >= 0) {
            error = "Reshape/View with a -1 dimension needs a known input shape (load the data)";
            return false;
        }
        target_shape.assign(dims.begin(), dims.end());
        return true;
    }

    size_t input_elements = 0;
    try {
        input_elements = ShapeElementCount(input_shape);
    } catch (...) {
        error = "Reshape/View input shape product overflows";
        return false;
    }

    target_shape.clear();
    target_shape.reserve(dims.size());
    if (infer_index >= 0) {
        if (known_product == 0 || input_elements % known_product != 0) {
            error = "Reshape/View inferred dimension is not divisible by input elements";
            return false;
        }
        dims[static_cast<size_t>(infer_index)] =
            static_cast<int64_t>(input_elements / known_product);
    } else if (known_product != input_elements) {
        error = "Reshape/View target shape must preserve element count";
        return false;
    }

    for (int64_t dim : dims) {
        target_shape.push_back(static_cast<size_t>(dim));
    }
    return true;
}

bool ParseIntParam(const std::map<std::string, std::string>& params,
                   const std::string& key,
                   int fallback,
                   int& out,
                   std::string& error) {
    auto it = params.find(key);
    if (it == params.end() || it->second.empty()) {
        out = fallback;
        return true;
    }
    try {
        out = std::stoi(it->second);
        return true;
    } catch (...) {
        error = key + " must be an integer";
        return false;
    }
}

bool ParsePositiveShapeParam(const std::map<std::string, std::string>& params,
                             const std::string& key,
                             const std::string& op_name,
                             std::vector<size_t>& dims,
                             std::string& error) {
    auto it = params.find(key);
    if (it == params.end() || it->second.empty()) {
        error = op_name + " requires a non-empty " + key + " parameter";
        return false;
    }

    std::string shape_str = it->second;
    shape_str.erase(std::remove(shape_str.begin(), shape_str.end(), '['), shape_str.end());
    shape_str.erase(std::remove(shape_str.begin(), shape_str.end(), ']'), shape_str.end());
    shape_str.erase(std::remove(shape_str.begin(), shape_str.end(), ' '), shape_str.end());

    dims.clear();
    std::stringstream ss(shape_str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            error = op_name + " shape contains an empty dimension";
            return false;
        }
        try {
            const int64_t dim = std::stoll(token);
            if (dim <= 0) {
                error = op_name + " shape dimensions must be positive";
                return false;
            }
            dims.push_back(static_cast<size_t>(dim));
        } catch (...) {
            error = op_name + " shape contains a non-integer dimension";
            return false;
        }
    }

    if (dims.empty()) {
        error = op_name + " requires at least one target dimension";
        return false;
    }
    return true;
}

bool NormalizeCompilerDim(int dim,
                          int rank,
                          bool allow_end,
                          const std::string& op_name,
                          int& normalized,
                          std::string& error) {
    const int min_dim = allow_end ? -rank - 1 : -rank;
    const int max_dim = allow_end ? rank : rank - 1;
    if (dim < min_dim || dim > max_dim) {
        error = op_name + " dimension is out of range";
        return false;
    }
    normalized = dim < 0 ? dim + rank + (allow_end ? 1 : 0) : dim;
    return true;
}

bool ResolveSqueezeTargetShape(const std::map<std::string, std::string>& params,
                               const std::vector<size_t>& input_shape,
                               std::vector<size_t>& target_shape,
                               std::string& error) {
    if (input_shape.empty()) {
        error = "Squeeze requires a known input shape";
        return false;
    }

    int dim = -1;
    if (!ParseIntParam(params, "dim", -1, dim, error)) {
        error = "Squeeze " + error;
        return false;
    }

    target_shape.clear();
    if (dim == -1) {
        for (size_t size : input_shape) {
            if (size != 1) {
                target_shape.push_back(size);
            }
        }
    } else {
        int axis = 0;
        if (!NormalizeCompilerDim(dim,
                                  static_cast<int>(input_shape.size()),
                                  false,
                                  "Squeeze",
                                  axis,
                                  error)) {
            return false;
        }
        if (input_shape[static_cast<size_t>(axis)] != 1) {
            error = "Squeeze selected dimension must have size 1";
            return false;
        }
        for (size_t i = 0; i < input_shape.size(); ++i) {
            if (i != static_cast<size_t>(axis)) {
                target_shape.push_back(input_shape[i]);
            }
        }
    }

    if (target_shape.empty()) {
        target_shape.push_back(1);
    }
    return true;
}

bool ResolveUnsqueezeTargetShape(const std::map<std::string, std::string>& params,
                                 const std::vector<size_t>& input_shape,
                                 std::vector<size_t>& target_shape,
                                 std::string& error) {
    if (input_shape.empty()) {
        error = "Unsqueeze requires a known input shape";
        return false;
    }

    int dim = 0;
    if (!ParseIntParam(params, "dim", 0, dim, error)) {
        error = "Unsqueeze " + error;
        return false;
    }

    int axis = 0;
    if (!NormalizeCompilerDim(dim,
                              static_cast<int>(input_shape.size()),
                              true,
                              "Unsqueeze",
                              axis,
                              error)) {
        return false;
    }

    target_shape.clear();
    target_shape.reserve(input_shape.size() + 1);
    for (int i = 0; i < static_cast<int>(input_shape.size()); ++i) {
        if (i == axis) {
            target_shape.push_back(1);
        }
        target_shape.push_back(input_shape[static_cast<size_t>(i)]);
    }
    if (axis == static_cast<int>(input_shape.size())) {
        target_shape.push_back(1);
    }
    return true;
}

bool ResolvePermuteTargetShape(const std::map<std::string, std::string>& params,
                               const std::vector<size_t>& input_shape,
                               std::vector<size_t>& target_shape,
                               std::vector<int>& normalized_dims,
                               std::string& error) {
    if (input_shape.empty()) {
        error = "Permute requires a known input shape";
        return false;
    }

    auto it = params.find("dims");
    if (it == params.end() || it->second.empty()) {
        error = "Permute requires a non-empty dims parameter";
        return false;
    }

    std::string dims_str = it->second;
    dims_str.erase(std::remove(dims_str.begin(), dims_str.end(), '['), dims_str.end());
    dims_str.erase(std::remove(dims_str.begin(), dims_str.end(), ']'), dims_str.end());
    dims_str.erase(std::remove(dims_str.begin(), dims_str.end(), ' '), dims_str.end());

    const int rank = static_cast<int>(input_shape.size());
    std::stringstream ss(dims_str);
    std::string token;
    normalized_dims.clear();
    std::vector<bool> seen(input_shape.size(), false);

    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            error = "Permute dims contains an empty dimension";
            return false;
        }

        int raw_dim = 0;
        try {
            raw_dim = std::stoi(token);
        } catch (...) {
            error = "Permute dims contains a non-integer dimension";
            return false;
        }

        int axis = 0;
        if (!NormalizeCompilerDim(raw_dim, rank, false, "Permute", axis, error)) {
            return false;
        }
        if (seen[static_cast<size_t>(axis)]) {
            error = "Permute dims must not contain duplicates";
            return false;
        }
        seen[static_cast<size_t>(axis)] = true;
        normalized_dims.push_back(axis);
    }

    if (normalized_dims.size() != input_shape.size()) {
        error = "Permute dims must match input rank";
        return false;
    }

    target_shape.clear();
    target_shape.reserve(normalized_dims.size());
    for (int axis : normalized_dims) {
        target_shape.push_back(input_shape[static_cast<size_t>(axis)]);
    }
    return true;
}

bool ResolveTensorBroadcastTargetShape(gui::NodeType type,
                                       const std::map<std::string, std::string>& params,
                                       const std::vector<size_t>& input_shape,
                                       std::vector<size_t>& target_shape,
                                       std::string& error) {
    const std::string op_name = type == gui::NodeType::TensorBroadcastTo
        ? "TensorBroadcastTo"
        : "TensorExpand";
    if (input_shape.empty()) {
        error = op_name + " requires a known input shape";
        return false;
    }
    if (!ParsePositiveShapeParam(params, "shape", op_name, target_shape, error)) {
        return false;
    }
    if (target_shape.size() < input_shape.size()) {
        error = op_name + " target sample rank must be >= input sample rank";
        return false;
    }

    const size_t sample_pad = target_shape.size() - input_shape.size();
    for (size_t axis = 0; axis < target_shape.size(); ++axis) {
        const size_t input_dim = axis < sample_pad ? 1 : input_shape[axis - sample_pad];
        const size_t target_dim = target_shape[axis];
        if (input_dim != 1 && input_dim != target_dim) {
            error = op_name + " target shape is not broadcast-compatible";
            return false;
        }
    }
    return true;
}

bool ResolveTensorIndexSelectTargetShape(const std::map<std::string, std::string>& params,
                                         const std::vector<size_t>& input_shape,
                                         std::vector<size_t>& target_shape,
                                         std::string& error) {
    try {
        const auto selection = ResolveTensorIndexSelection(params, input_shape);
        target_shape = input_shape;
        target_shape[static_cast<size_t>(selection.dim)] = selection.indices.size();
        return true;
    } catch (const std::invalid_argument& e) {
        error = e.what();
        return false;
    }
}

bool ResolveShapeOpTargetShape(gui::NodeType type,
                               const std::map<std::string, std::string>& params,
                               const std::vector<size_t>& input_shape,
                               std::vector<size_t>& target_shape,
                               std::string& error) {
    switch (type) {
        case gui::NodeType::Reshape:
        case gui::NodeType::View:
            return ResolveReshapeTargetShape(params, input_shape, target_shape, error);
        case gui::NodeType::Squeeze:
            return ResolveSqueezeTargetShape(params, input_shape, target_shape, error);
        case gui::NodeType::Unsqueeze:
            return ResolveUnsqueezeTargetShape(params, input_shape, target_shape, error);
        case gui::NodeType::Permute: {
            std::vector<int> ignored_dims;
            return ResolvePermuteTargetShape(params,
                                             input_shape,
                                             target_shape,
                                             ignored_dims,
                                             error);
        }
        case gui::NodeType::TensorBroadcastTo:
        case gui::NodeType::TensorExpand:
            return ResolveTensorBroadcastTargetShape(type,
                                                     params,
                                                     input_shape,
                                                     target_shape,
                                                     error);
        case gui::NodeType::TensorIndexSelect:
            return ResolveTensorIndexSelectTargetShape(params,
                                                       input_shape,
                                                       target_shape,
                                                       error);
        default:
            error = "Unsupported shape operation";
            return false;
    }
}

bool ResolveReductionTargetShape(gui::NodeType type,
                                 const std::map<std::string, std::string>& params,
                                 const std::vector<size_t>& input_shape,
                                 std::vector<size_t>& target_shape,
                                 std::string& error) {
    if (type != gui::NodeType::TensorSum &&
        type != gui::NodeType::TensorMean &&
        type != gui::NodeType::TensorMax &&
        type != gui::NodeType::TensorMin &&
        type != gui::NodeType::TensorProd &&
        type != gui::NodeType::TensorVar &&
        type != gui::NodeType::TensorStd) {
        error = "Unsupported tensor reduction";
        return false;
    }
    if (input_shape.empty()) {
        error = "Tensor reduction requires a known input shape";
        return false;
    }

    int dim = -1;
    if (!ParseIntParam(params, "dim", -1, dim, error)) {
        error = "Tensor reduction " + error;
        return false;
    }
    const bool keepdim = ParseBoolParam(params, "keepdim", false);

    target_shape.clear();
    if (dim == -1) {
        if (keepdim) {
            target_shape.assign(input_shape.size(), 1);
        } else {
            target_shape = {1};
        }
        return true;
    }

    if (dim < 0 || dim >= static_cast<int>(input_shape.size())) {
        error = "Tensor reduction dim is out of range";
        return false;
    }

    target_shape = input_shape;
    if (keepdim) {
        target_shape[static_cast<size_t>(dim)] = 1;
    } else {
        target_shape.erase(target_shape.begin() + dim);
        if (target_shape.empty()) {
            target_shape.push_back(1);
        }
    }
    return true;
}

bool ValidateTensorMaskParams(gui::NodeType type,
                              const std::map<std::string, std::string>& params,
                              std::string& error) {
    if (type == gui::NodeType::TensorCompare) {
        auto op_it = params.find("op");
        const std::string op = op_it != params.end() ? op_it->second : ">";
        if (op != ">" && op != ">=" && op != "<" &&
            op != "<=" && op != "==" && op != "!=") {
            error = "TensorCompare op must be one of >, >=, <, <=, ==, !=";
            return false;
        }

        float scalar = 0.0f;
        if (!ParseFloatParam(params, "scalar", 0.0f, scalar, error)) {
            error = "TensorCompare " + error;
            return false;
        }
        return true;
    }

    if (type == gui::NodeType::TensorLogicalMask) {
        auto op_it = params.find("op");
        const std::string op = op_it != params.end() ? op_it->second : "not";
        if (op != "not") {
            error = "TensorLogicalMask currently supports only op=not in the sequential runtime";
            return false;
        }
        return true;
    }

    error = "Unsupported tensor mask operation";
    return false;
}

void ValidateTrainingPathImplementationStatus(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& training_path_ids,
    TrainingConfiguration& config) {

    if (training_path_ids.empty()) {
        return;
    }

    auto& registry = NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) {
        registry.Initialize();
    }

    for (const auto& node : nodes) {
        if (training_path_ids.count(node.id) == 0) {
            continue;
        }

        if (gui::IsDecoderBlockNode(node.type) &&
            HasConnectedSelectedInputPinNamed(
                node,
                links,
                training_path_ids,
                "Memory")) {
            std::ostringstream msg;
            msg << "TransformerDecoder node '" << node.name
                << "' has a connected Memory input on the selected training "
                   "path, but Studio currently supports only decoder-only "
                   "causal self-attention through TransformerDecoderModule. "
                   "Seq2seq/cross-attention generation needs a graph-level "
                   "encoder-memory contract, shifted-token targets, causal "
                   "mask ownership, and inference/generation semantics before "
                   "it can compile truthfully.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        if (node.type == gui::NodeType::MultiHeadAttention &&
            (HasConnectedSelectedInputPinNamed(
                 node,
                 links,
                 training_path_ids,
                 "Key") ||
             HasConnectedSelectedInputPinNamed(
                 node,
                 links,
                 training_path_ids,
                 "Value") ||
             HasConnectedSelectedInputPinNamed(
                 node,
                 links,
                 training_path_ids,
                 "Context") ||
             HasConnectedSelectedInputPinNamed(
                 node,
                 links,
                 training_path_ids,
                 "Mask"))) {
            std::ostringstream msg;
            msg << "MultiHeadAttention node '" << node.name
                << "' has a connected Key/Value/Context/Mask input on the "
                   "selected "
                   "training path, but Studio currently supports only "
                   "single-input self-attention through "
                   "MultiHeadAttentionModule. Cross-attention and masking "
                   "need a graph-level multi-input tensor contract, mask ownership, "
                   "export/load metadata, and inference semantics before it "
                   "can compile truthfully.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        std::string target_design_key;
        if (gui::detail::IsDenseEncodedSequencePlaceholder(node,
                                                           target_design_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' is encoded as Dense but contains target-design marker '"
                << target_design_key
                << "'. This graph needs first-class sequence/NER nodes and "
                   "cannot be compiled as a Dense layer.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        // A setting the node's own implemented contract declares (Multi-Head
        // or Linear Attention's causal mask) is not a generative sketch.
        gui::MLNode undeclared_settings = node;
        if (const auto* meta = registry.GetMetadata(node.type);
            meta && meta->status == NodeImplementationStatus::Implemented) {
            for (const auto& parameter : meta->parameters) undeclared_settings.parameters.erase(parameter.name);
        }
        std::string generative_key;
        if (LooksLikeGenerativeTrainingSketch(undeclared_settings, generative_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' sketches decoder/generative training via '"
                << generative_key
                << "', but this is not the tested causal language-model "
                   "contract. Use an explicit TransformerDecoder stack with "
                   "shifted-token targets, token-level CrossEntropy, tokenizer "
                   "packaging, and the greedy generation path before marking "
                   "the graph as a supported generation workflow.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        std::string fine_tuning_key;
        if (LooksLikeImportedFineTuningSketch(node, fine_tuning_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' sketches imported/pretrained fine-tuning via '"
                << fine_tuning_key
                << "', but Studio training does not have a model-import to "
                   "training-graph contract. This path needs parameter "
                   "mapping, shape validation, freeze/unfreeze ownership, "
                   "optimizer-state compatibility, and tokenizer/preprocessor "
                   "packaging before it can compile truthfully.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        std::string detection_key;
        if (LooksLikeDetectionSegmentationTrainingSketch(node, detection_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' sketches detection/segmentation training via '"
                << detection_key
                << "', but Studio training does not have a detection target "
                   "schema or multi-head loss contract. This path needs "
                   "box/mask/class target materialization, variable-object "
                   "batching, detection heads, loss aggregation, NMS/evaluation "
                   "metrics, and output packaging before it can compile "
                   "truthfully.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id, node.name);
            continue;
        }

        std::string time_distributed_key;
        if (LooksLikeTimeDistributedTrainingSketch(node,
                                                   time_distributed_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' sketches per-timestep/per-token training via '"
                << time_distributed_key
                << "', but Studio training does not have a trainable "
                   "TimeDistributed wrapper. This path needs an inner-layer "
                   "binding, sequence-shape preservation, token-level loss "
                   "shape validation, padding ignore support, and per-token "
                   "metrics before it can compile truthfully.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id, node.name);
            continue;
        }

        std::string unread_key;
        if (AsksForUnreadTrainingStep(node, unread_key)) {
            AddIssue(config, IssueLevel::Error,
                     "'" + node.name + "' has the setting '" + unread_key +
                         "', which no step of the Engine reads: the model would train as if it were not there. "
                         "Remove the setting.",
                     node.id, node.name);
            continue;
        }

        std::string metric_learning_key;
        if (LooksLikeMetricLearningTrainingSketch(node,
                                                  metric_learning_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' sketches metric-learning training via '"
                << metric_learning_key
                << "', but no typed visual graph or TrainingExecutor "
                   "owner is registered for the workflow.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id, node.name,
                     errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        std::string gnn_key;
        if (LooksLikeGNNTrainingSketch(node, gnn_key)) {
            std::ostringstream msg;
            msg << "Node '" << node.name
                << "' sketches graph-neural-network/GNN training via '"
                << gnn_key
                << "', but Studio training does not have a graph batch "
                   "contract. This path needs graph batch schemas, "
                   "edge-index/adjacency routing, message-passing kernels, "
                   "node/edge/graph target contracts, neighborhood batching, "
                   "and graph-level output packaging before it can compile "
                   "truthfully.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id, node.name);
            continue;
        }

        const auto training_support =
            ResolvePipelineTrainingBackendSupport(node.type);
        if (!training_support.compile_supported &&
            training_support.mode ==
                PipelineTrainingBackendSupportMode::UnsupportedSequentialModelLayer) {
            std::ostringstream msg;
            msg << "Node '" << node.name << "' "
                << training_support.reason;
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        // The catalog has one generic entry for every extension node;
        // ValidateExtensionNodes reports each by its own state.
        if (node.type == gui::NodeType::PluginCustom) {
            continue;
        }

        const NodeMetadata* metadata = registry.GetMetadata(node.type);
        if (!metadata) {
            continue;
        }
        if (metadata->status == NodeImplementationStatus::Implemented) {
            continue;
        }
        if (IsGraphRuntimeFanInOp(node.type)) {
            continue;
        }

        std::ostringstream msg;
        msg << "Node '" << node.name << "' is "
            << ImplementationStatusLabel(metadata->status)
            << " and cannot run in the training path";
        if (!metadata->brief_description.empty()) {
            msg << " (" << metadata->brief_description << ")";
        }
        AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                 node.name, errors::Compiler::UnsupportedTrainingNode);
    }
}

// Extension nodes (TOFIX125) are never passed over: the layer loop only
// handles node types it knows, so without this an extension node on the
// training path would be left out of the model with no message.
void ValidateExtensionNodes(
    const std::vector<gui::MLNode>& nodes,
    const std::unordered_set<int>& training_path_ids,
    TrainingConfiguration& config) {

    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::PluginCustom) {
            continue;
        }
        const bool on_training_path = training_path_ids.count(node.id) > 0;
        const auto descriptor =
            ExtensionNodeRegistry::Instance().Find(node.extension_type_id);

        if (!descriptor.has_value()) {
            AddIssue(config,
                     on_training_path ? IssueLevel::Error : IssueLevel::Warning,
                     "Extension node '" + node.extension_type_id +
                         "' is not installed. Install and approve the "
                         "extension that provides it, or remove the node.",
                     node.id, node.name,
                     errors::External::PluginDependencyFailure);
            continue;
        }

        if (!node.extension_load_note.empty()) {
            AddIssue(config, IssueLevel::Warning,
                     "Extension node '" + node.extension_type_id +
                         "' is not the one this graph was saved with. " +
                         node.extension_load_note,
                     node.id, node.name);
        }
        if (!on_training_path) {
            continue;
        }

        if (descriptor->kind == ExtensionNodeKind::Signal) {
            AddIssue(config, IssueLevel::Error,
                     "'" + node.name + "' is a simulation node (" +
                         node.extension_type_id +
                         ") and cannot be part of a trained model. Take it "
                         "off the path between the data and the loss.",
                     node.id, node.name,
                     errors::Compiler::UnsupportedTrainingNode);
            continue;
        }

        // A trainable node on the training path becomes a layer in the
        // layer loop (CompileExtensionLayer), which reports shape problems;
        // a loss node becomes the training objective.
    }
}

// A trainable extension node on the training path: one CompiledLayer whose
// output shape comes from the extension's own shape function. False when
// the node cannot be compiled; the reason is an issue on the node.
bool CompileExtensionLayer(const gui::MLNode& node,
                           const std::vector<size_t>& input_shape,
                           TrainingConfiguration& config,
                           CompiledLayer& layer) {
    const auto descriptor =
        ExtensionNodeRegistry::Instance().Find(node.extension_type_id);
    const auto factory =
        ExtensionNodeRegistry::Instance().TensorFactory(node.extension_type_id);
    // Missing and simulation nodes were reported by ValidateExtensionNodes.
    if (!descriptor || descriptor->kind != ExtensionNodeKind::TensorLayer || !factory) {
        return false;
    }

    ExtensionShapeResult shape;
    try {
        shape = factory->InferOutputShape(input_shape, node.parameters);
    } catch (const std::exception& e) {
        AddIssue(config, IssueLevel::Error,
                 "Extension node '" + node.extension_type_id +
                     "' failed to work out its output shape: " + e.what(),
                 node.id, node.name, errors::Compiler::TensorShapeMismatch);
        return false;
    }
    if (!shape.ok) {
        AddIssue(config, IssueLevel::Error,
                 "Extension node '" + node.extension_type_id + "' cannot take input " +
                     FormatTensorShape(input_shape) +
                     (shape.error.empty() ? std::string() : ": " + shape.error),
                 node.id, node.name, errors::Compiler::TensorShapeMismatch);
        return false;
    }

    layer.type = gui::NodeType::PluginCustom;
    layer.node_id = node.id;
    layer.name = gui::EffectiveNodeName(node);
    layer.parameters = node.parameters;
    layer.extension_type_id = node.extension_type_id;
    layer.extension_version = descriptor->version;
    layer.input_shape = input_shape;
    layer.output_shape = shape.output_shape;
    return true;
}

void CollectGraphRuntimeOpNodeIds(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::vector<int>& sorted_node_ids,
    const std::unordered_set<int>& training_path_ids,
    int fused_concat_node_id,
    TrainingConfiguration& config) {
    if (training_path_ids.empty()) {
        return;
    }

    std::unordered_map<int, const gui::MLNode*> by_id;
    by_id.reserve(nodes.size());
    for (const auto& node : nodes) {
        by_id[node.id] = &node;
    }

    for (int node_id : sorted_node_ids) {
        if (training_path_ids.count(node_id) == 0) {
            continue;
        }

        auto it = by_id.find(node_id);
        if (it == by_id.end()) {
            continue;
        }
        const gui::MLNode& node = *it->second;
        if (node.type == gui::NodeType::Split) {
            // Fan-out (TOFIX140 A2): one input, Output 1 = the first
            // split_size entries along dim, Output 2 = the rest.
            if (CountConnectedSelectedTensorInputs(node, links, training_path_ids) != 1) {
                AddIssue(config, IssueLevel::Error,
                         "Split '" + node.name + "' needs its input connected",
                         node.id, node.name);
                continue;
            }
            try {
                const int dim = spatial::ParseIntParam(node.parameters, "dim", 1);
                const int split_size = spatial::ParseIntParam(node.parameters, "split_size", 1);
                if (dim == 0) {
                    AddIssue(config, IssueLevel::Error,
                             "Split dim 0 is the batch; split a sample dimension (dim 1 = features)",
                             node.id, node.name, errors::Compiler::InvalidParameter);
                    continue;
                }
                if (split_size < 1) {
                    AddIssue(config, IssueLevel::Error,
                             "Split split_size must be at least 1",
                             node.id, node.name, errors::Compiler::InvalidParameter);
                    continue;
                }
            } catch (const std::invalid_argument& error) {
                AddIssue(config, IssueLevel::Error, std::string("Split ") + error.what(),
                         node.id, node.name, errors::Compiler::InvalidParameter);
                continue;
            }
            config.graph_op_node_ids.push_back(node.id);
            continue;
        }
        if (!IsGraphRuntimeFanInOp(node.type) || node.id == fused_concat_node_id) {
            continue;
        }

        const int connected_inputs =
            CountConnectedSelectedTensorInputs(node, links, training_path_ids);
        if (connected_inputs < 2) {
            std::ostringstream msg;
            msg << "Graph runtime node '" << node.name
                << "' requires at least two connected tensor inputs";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id, node.name);
            continue;
        }
        if ((IsGraphRuntimeBinaryMaskOp(node.type) ||
             IsGraphRuntimeLinalgOp(node.type)) &&
            connected_inputs != 2) {
            std::ostringstream msg;
            msg << "Graph runtime node '" << node.name
                << "' requires exactly two connected tensor inputs";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id, node.name);
            continue;
        }
        if (IsGraphRuntimeBinaryMaskOp(node.type)) {
            auto op_it = node.parameters.find("op");
            const std::string op = op_it != node.parameters.end()
                ? op_it->second
                : (node.type == gui::NodeType::TensorCompare ? ">" : "and");
            if (node.type == gui::NodeType::TensorCompare &&
                op != ">" && op != ">=" && op != "<" &&
                op != "<=" && op != "==" && op != "!=") {
                AddIssue(config, IssueLevel::Error,
                         "TensorCompare graph op must use one of >, >=, <, <=, ==, !=",
                         node.id, node.name);
                continue;
            }
            if (node.type == gui::NodeType::TensorLogicalMask &&
                op != "and" && op != "or") {
                AddIssue(config, IssueLevel::Error,
                         "TensorLogicalMask graph op supports only op=and or op=or with two inputs",
                         node.id, node.name);
                continue;
            }
        }

        // Runtime tensor-shape checks remain in GraphExecutableModel, where
        // concrete shapes and broadcast/concat dimensions are known. The
        // compiler only records deliberately-enabled graph ops here.
        config.graph_op_node_ids.push_back(node.id);
    }
}

// Word + POS sequence tagging (TOFIX112 / TOFIX58 phase 2): the supported
// route is two Embedding nodes fed by the same batch output and joined by a
// Concatenate on the feature axis (Input 1 = word ids, Input 2 = POS ids).
// It compiles to one SequenceFeatureFusionModule, which reads the packed
// [batch, seq, 2] word/POS ids; any other Concatenate fed by an Embedding is
// rejected here rather than silently linearized.
struct SequenceFeatureFusionPlan {
    int concat_node_id = -1;
    int word_node_id = -1;
    int pos_node_id = -1;
};

std::optional<SequenceFeatureFusionPlan> DetectSequenceFeatureFusion(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::unordered_set<int>& training_path_ids,
    TrainingConfiguration& config) {
    const bool pos_declared =
        config.sequence_batch.enabled && !config.sequence_batch.pos_column.empty();
    std::optional<SequenceFeatureFusionPlan> plan;
    for (const auto& verdict :
         AnalyzeSequenceFusion(nodes, links, training_path_ids, pos_declared)) {
        if (verdict.Compiles()) {
            plan = SequenceFeatureFusionPlan{
                verdict.concat_node_id, verdict.word_node_id, verdict.pos_node_id};
            continue;
        }
        const gui::MLNode* concat = FindNodeById(nodes, verdict.concat_node_id);
        AddIssue(config, IssueLevel::Error, SequenceFusionIssueMessage(verdict),
                 verdict.concat_node_id, concat ? concat->name : std::string{},
                 errors::Compiler::UnsupportedTrainingNode);
    }
    return plan;
}

// The fused layer's word_* / pos_* parameters, from the two Embedding nodes.
CompiledLayer MakeSequenceFeatureFusionLayer(const gui::MLNode& word,
                                             const gui::MLNode& pos,
                                             const gui::MLNode& concat) {
    CompiledLayer layer;
    layer.type = gui::NodeType::Concatenate;
    layer.node_id = concat.id;
    layer.name = concat.name;
    layer.parameters["sequence_feature_fusion"] = "true";
    const std::pair<const char*, const gui::MLNode*> sources[] = {{"word_", &word}, {"pos_", &pos}};
    for (const auto& [prefix, node] : sources) {
        for (const char* key : {"num_embeddings", "embedding_dim", "padding_idx"}) {
            const auto it = node->parameters.find(key);
            if (it != node->parameters.end() && !it->second.empty()) {
                layer.parameters[std::string(prefix) + key] = it->second;
            }
        }
    }
    return layer;
}
} // anonymous namespace

void ReadDataSplitParameters(const gui::MLNode& split_node, TrainingConfiguration& config) {
    try {
        if (split_node.parameters.count("train_ratio")) config.train_ratio = std::stof(split_node.parameters.at("train_ratio"));
        if (split_node.parameters.count("val_ratio")) config.val_ratio = std::stof(split_node.parameters.at("val_ratio"));
        if (split_node.parameters.count("test_ratio")) config.test_ratio = std::stof(split_node.parameters.at("test_ratio"));
        if (split_node.parameters.count("seed")) config.split_seed = std::stoi(split_node.parameters.at("seed"));
        if (split_node.parameters.count("stratified"))
            config.stratified = IsTruthyParameterValue(split_node.parameters.at("stratified"));
        // The split's own Shuffle (SplitPolicy::shuffle): the Data Loader's
        // shuffle orders the batches and no longer decides this.
        if (split_node.parameters.count("shuffle"))
            config.dataset_roles.policy.shuffle = IsTruthyParameterValue(split_node.parameters.at("shuffle"));
        config.dataset_roles.policy.whole_classes = SplitsWholeClasses(split_node.parameters);
    } catch (const std::exception& e) {
        spdlog::warn("GraphCompiler: DataSplit param parse error ({}) - using defaults", e.what());
    }
}

// A time-to-event target (TOFIX269 269.1): a Cox loss reads the Data Input's
// Label column as the time and its Event column as the event (1 / 0), Float
// [B, 2]. Refused, in words for any dataset: no event column, the event
// column the label itself or not in the table, a target the graph makes, a
// time-to-event loss beside other losses; on a table in memory, a time that
// is not a number above 0, event values other than 0 and 1, no event at all
// (the Train rows are checked again before the first batch). An Event column
// without a time-to-event loss is not read as the target: said, and dropped.
static void ResolveTimeToEventTarget(const gui::MLNode* dataset_node, const gui::MLNode* loss_node,
                              const std::vector<const gui::MLNode*>& loss_nodes, TrainingConfiguration& config) {
    const bool time_to_event_loss = loss_node && IsTimeToEventLossType(loss_node->type);
    const int input_id = dataset_node ? dataset_node->id : -1;
    const std::string input_name = dataset_node ? dataset_node->name : std::string();
    if (!time_to_event_loss) {
        if (!config.target.event_column.empty() && loss_node) {
            AddIssue(config, IssueLevel::Warning,
                     "The Event column '" + config.target.event_column + "' is read only by a time-to-event loss "
                     "(Cox Loss); with " + LossDisplayName(loss_node->type) + " it is not the target",
                     input_id, input_name, errors::Compiler::InvalidParameter);
        }
        config.target.event_column.clear();
        for (const gui::MLNode* other : loss_nodes) {
            if (other && IsTimeToEventLossType(other->type))
                AddIssue(config, IssueLevel::Error,
                         "'" + other->name + "' trains alone: a Cox Loss's risk sets are its batch's rows, so it "
                         "takes no other loss beside it",
                         other->id, other->name, errors::Compiler::GenericIssue);
        }
        return;
    }
    const std::string loss_name = "'" + loss_node->name + "'";
    if (loss_nodes.size() > 1) {
        AddIssue(config, IssueLevel::Error,
                 loss_name + " trains alone: a Cox Loss's risk sets are its batch's rows, so it takes no other loss "
                 "beside it",
                 loss_node->id, loss_node->name, errors::Compiler::GenericIssue);
    }
    // Images, audio clips, recordings and token sequences are read a file
    // (or a sequence) at a time, not as a table's rows: no time and event per
    // row. Text whose steps make a table (a vectorizer's columns) is read by
    // row like any table.
    const DatasetModality modality = dataset_node ? DatasetModalityFromNode(*dataset_node) : DatasetModality::Unknown;
    const char* not_a_table = modality == DatasetModality::Image          ? "images"
                              : modality == DatasetModality::Audio        ? "audio clips"
                              : modality == DatasetModality::PairedSpeech ? "recordings with their text"
                              : config.sequence_batch.enabled             ? "token sequences"
                                                                          : nullptr;
    if (not_a_table) {
        AddIssue(config, IssueLevel::Error,
                 loss_name + " needs a table: time-to-event training reads one time and one event per row of a "
                     "table (CSV, Parquet, a pipeline's output), and '" + input_name + "' holds " + not_a_table +
                     ". Put the times and events in a table, with the features as its other columns",
                 loss_node->id, loss_node->name, errors::Data::RequiredLabelColumnMissing);
        return;
    }
    if (config.target.value_kind != TargetValueKind::TimeToEvent || config.target.IsGeneratedByGraph() ||
        config.is_time_series) {
        AddIssue(config, IssueLevel::Error,
                 loss_name + " reads a table's time and event columns (the Data Input's Label and Event columns); "
                 "this graph makes its own targets" +
                     (config.target.producer_node_name.empty() ? std::string()
                                                               : " ('" + config.target.producer_node_name + "')"),
                 loss_node->id, loss_node->name, errors::Data::RequiredLabelColumnMissing);
        return;
    }
    const std::string& time_column = config.target.primary_column;
    const std::string& event_column = config.target.event_column;
    if (event_column.empty()) {
        AddIssue(config, IssueLevel::Error,
                 loss_name + " needs an event column: set the Event column beside the Label column on '" + input_name +
                     "' (1 = the event happened, 0 = censored; the label is the time)",
                 input_id, input_name, errors::Data::RequiredLabelColumnMissing);
        return;
    }
    if (time_column.empty()) return;  // the missing label is refused on its own
    if (event_column == time_column) {
        AddIssue(config, IssueLevel::Error,
                 "The Event column and the Label column are both '" + time_column +
                     "': the label is the time, the event column says whether the event happened",
                 input_id, input_name, errors::Compiler::InvalidParameter);
        return;
    }
    config.target.width = 2;
    std::shared_ptr<arrow::Schema> schema;
    std::shared_ptr<arrow::Table> table;
    if (auto arrow_dataset = GraphArrowDataset(config.dataset_name)) {
        schema = arrow_dataset->GetSchema();
        table = arrow_dataset->GetArrowTable();
    } else if (auto parquet_dataset = GraphParquetDataset(config.dataset_name)) {
        schema = parquet_dataset->GetSchema();
    }
    if (!schema) return;
    if (schema->GetFieldIndex(event_column) < 0) {
        if (config.training_data_needs_pipeline_run) {
            AddIssue(config, IssueLevel::Warning,
                     "Event column '" + event_column + "' is not in '" + config.dataset_name +
                         "'; the steps before the Data Split must make it (checked when they run)",
                     input_id, input_name, errors::Compiler::InvalidParameter);
        } else {
            AddIssue(config, IssueLevel::Error,
                     "Event column '" + event_column + "' is not in '" + config.dataset_name + "'",
                     input_id, input_name, errors::Data::RequiredLabelColumnMissing);
        }
        return;
    }
    // A table in memory with no step before the Split: every row, now.
    if (!table || config.training_data_needs_pipeline_run || schema->GetFieldIndex(time_column) < 0) return;
    TimeToEventCounts counts;
    std::string error;
    TimeToEventCheck words(time_column, event_column);
    if (!CheckTimeToEventTable(*table, time_column, event_column, counts, error)) {
        AddIssue(config, IssueLevel::Error, "The time-to-event target cannot be read: " + error, input_id, input_name,
                 errors::Data::RequiredLabelColumnMissing);
        return;
    }
    if (const std::string problem = words.Problem(counts, ""); !problem.empty()) {
        std::string sentence = problem;
        sentence[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(sentence[0])));
        AddIssue(config, IssueLevel::Error, sentence, input_id, input_name, errors::Compiler::InvalidParameter);
        return;
    }
    AddIssue(config, IssueLevel::Info,
             "Time-to-event target: '" + time_column + "' is the time, '" + event_column + "' the event (" +
                 TimeToEventCheck::Summary(counts) + ")",
             input_id, input_name, errors::Compiler::GenericIssue);
}

// What an Audio Augmentation's Noise and Rooms pins read (TOFIX251 251.21a),
// into `config`, compiled without them: each a Data Input of its own, wired
// straight to the pin, with loaded recordings.
static void CompileAugmentationRecordings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                          bool allow_unloaded_data, TrainingConfiguration& config) {
    AudioPreprocessingConfig& sound = config.audio_preprocessing;
    if (!sound.has_augmentation) return;  // no run reads the node
    AudioAugmentationSpec& spec = sound.augmentation;
    const std::unordered_set<int> only_recordings = RecordingsInputIds(nodes, links);
    std::unordered_set<int> read_pins;
    for (const RecordingsLink& link : RecordingsLinks(nodes, links)) {
        const gui::MLNode& from = *link.from;
        const std::string pin = "'" + link.to->name + "': its " + link.pin->name + " pin ";
        const bool rooms = link.pin->name == kRoomsPin;
        const std::string what = rooms ? "room recordings" : "noise recordings";
        const auto refuse = [&](const gui::MLNode& on, const std::string& why, const std::string& code) {
            AddIssue(config, IssueLevel::Error, why, on.id, on.name, code);
        };
        if (!read_pins.insert(link.pin->id).second) {
            refuse(*link.to, pin + "reads one Data Input, and '" + from.name + "' is wired to it too: remove one of the links",
                   errors::Compiler::InvalidConnectivity);
            continue;
        }
        if (from.type != gui::NodeType::DataInput) {
            refuse(*link.to,
                   pin + "reads '" + from.name + "', and it takes a Data Input directly: the " + what +
                       " are no rows of the run, so no Data Split and no other step comes before the pin",
                   errors::Compiler::InvalidConnectivity);
            continue;
        }
        if (!only_recordings.count(from.id)) {
            refuse(*link.to,
                   pin + "reads '" + from.name + "', which gives the run its clips too: Train clips would hear Validation "
                         "and Test clips. Add another Data Input for the " + what,
                   errors::Compiler::InvalidConnectivity);
            continue;
        }
        if (rooms && spec.rooms == AudioRooms::Made) {
            AddIssue(config, IssueLevel::Warning,
                     pin + "is wired to '" + from.name + "', and its Rooms setting is Made by the Engine, so those "
                           "recordings are not read: set Rooms to the pin, or remove the link",
                     link.to->id, link.to->name);
            continue;
        }
        const std::string dataset = DatasetNameFromNode(from);
        const auto same_as = [&dataset](const gui::MLNode& node) {
            return node.type == gui::NodeType::DataInput && !dataset.empty() && DatasetNameFromNode(node) == dataset;
        };
        if (const auto clips_of_run = std::find_if(
                nodes.begin(), nodes.end(),
                [&](const gui::MLNode& node) { return !only_recordings.count(node.id) && same_as(node); });
            clips_of_run != nodes.end()) {
            refuse(from,
                   "'" + from.name + "' feeds the " + link.pin->name + " pin of '" + link.to->name + "' and holds the same "
                       "recordings as '" + clips_of_run->name + "', the run's clips: choose a folder of " + what,
                   errors::Compiler::InvalidConnectivity);
            continue;
        }
        if (!GraphDatasetIsRegistered(dataset)) {
            if (!allow_unloaded_data) {
                refuse(from, "Data is not loaded - open the node and click Apply", errors::Compiler::DataNotLoaded);
                continue;
            }
        } else if (!GraphDatasetIsKind(dataset, GraphDatasetKind::Audio) || gui::IsPairedSpeechDataInput(from)) {
            refuse(from,
                   "'" + from.name + "' feeds the " + link.pin->name + " pin of '" + link.to->name +
                       "', which reads a folder of recordings (Audio), and it holds other data",
                   errors::Compiler::InvalidConnectivity);
            continue;
        }
        const auto clips = GraphAudioClipsOf(dataset);
        if (rooms && clips && clips->manifest && sound.spec.sample_rate > 0) {
            if (const std::string refusal = RoomRecordingsRefusal(*clips->manifest, sound.spec.sample_rate);
                !refusal.empty()) {
                refuse(from, "'" + from.name + "' feeds the Rooms pin of '" + link.to->name + "': " + refusal,
                       errors::Compiler::InvalidConnectivity);
                continue;
            }
        }
        (rooms ? spec.rooms_dataset : spec.noise_dataset) = dataset;
    }
}

TrainingConfiguration GraphCompiler::Compile(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    bool allow_unloaded_data,
    Purpose purpose)
{
    // A Mel to Audio node trains nothing: the graph compiles as it does
    // without the node, so no plan, layer or check can see it, and the node
    // is checked against the result.
    const auto speak_only = [](const gui::MLNode& node) { return node.type == gui::NodeType::MelToAudio; };
    if (std::any_of(nodes.begin(), nodes.end(), speak_only)) {
        std::unordered_set<int> set_aside;
        std::vector<gui::MLNode> trained_nodes;
        for (const auto& node : nodes) {
            if (speak_only(node)) set_aside.insert(node.id);
            else trained_nodes.push_back(node);
        }
        std::vector<gui::NodeLink> trained_links;
        for (const auto& link : links)
            if (!set_aside.count(link.from_node) && !set_aside.count(link.to_node)) trained_links.push_back(link);
        TrainingConfiguration config = Compile(trained_nodes, trained_links, allow_unloaded_data, purpose);
        CompileMelToAudio(nodes, links, config);
        config.is_valid = !config.HasErrors();
        config.error_message = JoinErrorMessages(config.issues);
        return config;
    }

    // The recordings an Audio Augmentation's Noise and Rooms pins read are no
    // rows of the run: the graph compiles as it does with nothing wired to
    // them, so no split, label or shape check takes them for its data, and
    // they are checked against the result.
    const bool recordings_wired = !RecordingsLinks(nodes, links).empty();
    TrainingConfiguration config;
    if (recordings_wired) {
        const std::unordered_set<int> recordings = RecordingsInputIds(nodes, links);
        std::vector<gui::MLNode> run_nodes;
        for (const auto& node : nodes)
            if (!recordings.count(node.id)) run_nodes.push_back(node);
        config = CompileRun(run_nodes, LinksOfRows(nodes, links), allow_unloaded_data, purpose);
    } else {
        config = CompileRun(nodes, links, allow_unloaded_data, purpose);
    }
    const size_t found = config.issues.size();
    if (recordings_wired) CompileAugmentationRecordings(nodes, links, allow_unloaded_data, config);
    // What a noise removal run hears is known only now. A model read back for
    // use hears what it is given: its noises need not be there.
    if (purpose == Purpose::Training) {
        CheckNoiseRemoval(nodes, config);
        CheckLoaderSettings(nodes, config);
    }
    if (config.issues.size() == found) return config;
    config.is_valid = !config.HasErrors();
    config.error_message = JoinErrorMessages(config.issues);
    return config;
}

TrainingConfiguration GraphCompiler::CompileRun(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    bool allow_unloaded_data,
    Purpose purpose)
{
    const auto compile_started = std::chrono::steady_clock::now();
    auto stage_start = compile_started;
    std::vector<std::pair<const char*, double>> stage_ms;
    auto timing = [&](const char* name) {
        const auto now = std::chrono::steady_clock::now();
        stage_ms.emplace_back(name, std::chrono::duration<double, std::milli>(now-stage_start).count());
        stage_start = now;
    };
    // A reinforcement learning graph compiles on its own (TOFIX195 S4.3)
    if (std::any_of(nodes.begin(), nodes.end(), [](const gui::MLNode& n) { return IsRLGraphNode(n.type); }))
        return CompileReinforcementLearning(nodes, links);

    TrainingConfiguration config;
    timing("configuration");

    // === Structural validation ===
    // Collect all structural errors at once (the old ValidateGraph stopped
    // at the first one). is_valid is determined at the end of Compile by
    // checking whether config.issues contains any Error-level entries.
    const gui::MLNode* dataset_node = FindTrainingDataInput(nodes, links);
    timing("dataset_topology");
    const std::unordered_set<int> dataset_reachable =
        dataset_node
            ? CollectReachableNodeIds(dataset_node->id, links)
            : std::unordered_set<int>{};
    // Every loss the Data Input reaches, in node id order (TOFIX251 251.15):
    // the graph trains on their weighted sum. With none, the graph's first
    // loss node, for the refusals that name it. `loss_node` is the first.
    std::vector<const gui::MLNode*> loss_nodes = TrainingLossNodes(nodes, dataset_reachable);
    const gui::MLNode* loss_node = loss_nodes.empty() ? nullptr : loss_nodes.front();
    const gui::MLNode* optimizer_node = FindOptimizerNode(nodes);
    const std::unordered_set<int> training_path_ids =
        TrainingPathIds(dataset_node, dataset_reachable, loss_nodes, links);
    // Ignore side branches of the same input when selecting the training
    // split and loader. Incomplete graphs still need compiler diagnostics.
    const auto& data_path = training_path_ids.empty() ? dataset_reachable : training_path_ids;
    timing("path_resolution");
    config.target = InferTargetContract(
        nodes, training_path_ids, loss_node);
    timing("target_contract");
    if (config.target.IsGeneratedByGraph()) {
        CYXWIZ_BUILDER_INFO(
            "GraphCompiler: target contract resolved from graph node '{}' "
            "(column='{}', width={}); a raw Data Input label is not required",
            config.target.producer_node_name,
            config.target.primary_column,
            config.target.width);
    }

    if (nodes.empty()) {
        AddIssue(config,
                 IssueLevel::Error,
                 "Graph is empty - add nodes to create a model",
                 -1,
                 "",
                 errors::Compiler::MissingTrainingPathNode);
    } else {
        if (!dataset_node) {
            AddIssue(config, IssueLevel::Error,
                     "Graph must have a DataInput node",
                     -1,
                     "",
                     errors::Compiler::MissingTrainingPathNode);
        }
        if (!loss_node) {
            AddIssue(config, IssueLevel::Error,
                     "Graph must have a loss function (MSELoss, CrossEntropyLoss, etc.)",
                     -1,
                     "",
                     errors::Compiler::MissingTrainingPathNode);
        }
        if (!optimizer_node) {
            AddIssue(config, IssueLevel::Error,
                     "Graph must have an optimizer connected to its training loss",
                     -1,
                     "",
                     errors::Compiler::MissingTrainingPathNode);
        }
        bool has_model_layer = false;
        for (const auto& node : nodes) {
            if (IsModelLayer(node.type) || IsTrainableExtensionLayer(node)) { has_model_layer = true; break; }
        }
        if (!has_model_layer) {
            AddIssue(config, IssueLevel::Error,
                     "Graph must have at least one model layer (Dense, Conv2D, etc.)",
                     -1,
                     "",
                     errors::Compiler::MissingTrainingPathNode);
        }
        if (HasCycle(nodes, links)) {
            AddIssue(config, IssueLevel::Error,
                     "Graph contains a cycle - remove circular connections",
                     -1,
                     "",
                     errors::Compiler::InvalidConnectivity);
        }

        // Pin-connectivity checks. The runtime currently ignores pin
        // topology (reads dataset_name from registry instead), so a
        // graph with a disconnected Loss.Targets pin will train
        // anyway. These checks make the canvas the source of truth at
        // compile time so users can't ship a visually-broken graph.
        ValidateRequiredInputsConnected(nodes, links, config);
        ValidateRequiredOutputsConnected(nodes, links, config);
        ValidateLossTargetsReachLabels(nodes, links, config);
        ValidateLossPredictionsReachModel(nodes, links, config);
        ValidateLabelsStayOutOfModel(nodes, links, config);
        ValidateOptimizerReachesLoss(nodes, links, config);
        for (const gui::MLNode* loss : loss_nodes) ValidateSingleDatasetSourceForSelectedLoss(nodes, loss, links, config);
        ValidateExtensionNodes(nodes, training_path_ids, config);
        // Fitted values reach only the State input of the same kind of node
        // (TOFIX253); the canvas refuses such a link, a saved file may hold one.
        for (const auto& issue : CheckFittedStateLinks(nodes, links)) {
            AddIssue(config, IssueLevel::Error, issue.message, issue.node_id, issue.node_name,
                     errors::Compiler::InvalidConnectivity);
        }

        // A note, not a warning: Data Studio (Explore, Validate) checks the
        // data without a node; a reachable inspection node also counts.
        if (dataset_node && !HasReachablePreTrainInspectionNode(nodes, dataset_reachable)) {
            AddIssue(config, IssueLevel::Info,
                     "Check the data before a long training: Data Studio's Explore and Validate show "
                     "missing values, class balance and column types",
                     dataset_node->id, dataset_node->name, errors::Compiler::DataCheckSuggested);
        }
    }

    timing("structural_validation");
    // The recordings without the ones the graph leaves out, for the rest of the
    // compile (the longest one is the model's input length in Whole clip mode).
    std::optional<ClipsOfFilteredDataset> filtered_clips;
    // The Data Loader the run batches by, and the pins it saves.
    const gui::MLNode* run_loader =
        dataset_node ? FindFirstReachableNodeOfType(nodes, data_path, gui::NodeType::DataLoader) : nullptr;
    SavedPins saved_pins;
    DataAsAnswer own_input;      // the losses whose targets are the rows the model reads
    bool no_shares_to_keep = false;  // no loss reads a label, and none is chosen
    const GraphKinds model_kinds = KindsOf([this](const gui::MLNode& node) { return IsModelNode(node); });
    // Extract dataset configuration
    if (dataset_node) {
        // dataset_name is what DataInputDialog::Apply writes when a dataset
        // is loaded; the older "dataset" key is still read (Properties shows
        // it as an alias).
        config.dataset_name = DatasetNameFromNode(*dataset_node);
        config.dataset_roles.train = DatasetSourceFromNode(
            *dataset_node, /*externally_supplied=*/true);

        const gui::MLNode* role_split = FindFirstReachableNodeOfType(
            nodes, data_path, gui::NodeType::DataSplit);
        if (const auto filters = FiltersOfTrainingFiles(role_split, nodes, links, data_path); !filters.empty()) {
            CompileMediaRowFilters(filters, config);
            if (auto clips = ClipsWithoutExcludedFiles(config))
                filtered_clips.emplace(config.dataset_name, std::move(*clips));
        }
        if (role_split) {
            bool train_has_connection = false;
            bool train_has_multiple_sources = false;
            const auto* topology_train = FindDatasetSourceConnectedToSplitInput(
                nodes, links, *role_split, "Training Dataset",
                &train_has_connection, &train_has_multiple_sources,
                &config.training_data_needs_pipeline_run);
            if (train_has_multiple_sources) {
                AddIssue(config, IssueLevel::Error,
                         "Data Split 'Training Dataset' accepts exactly one "
                         "Dataset source",
                         role_split->id, role_split->name,
                         errors::Compiler::InvalidConnectivity);
            } else if (train_has_connection && !topology_train) {
                const gui::MLNode* picture_step = nullptr;
                for (const int id : CollectAncestorNodeIds(role_split->id, links))
                    if (const auto* before = FindNodeById(id, nodes); before && IsPictureStepNode(before->type)) picture_step = before;
                AddIssue(config, IssueLevel::Error,
                         picture_step ? "'" + picture_step->name + "' changes pictures, and the Data Split before which it stands "
                                            "divides the rows they belong to: put it after the Data Loader"
                                      : std::string("Training role must originate from one Data Input Dataset output"),
                         picture_step ? picture_step->id : role_split->id, picture_step ? picture_step->name : role_split->name,
                         errors::Compiler::InvalidConnectivity);
            } else if (topology_train && topology_train->id != dataset_node->id) {
                AddIssue(config, IssueLevel::Error,
                         "Selected Training Dataset does not match the source "
                         "connected to Data Split",
                         role_split->id, role_split->name,
                         errors::Compiler::InvalidConnectivity);
            }

            const auto resolve_optional_role = [&](
                const char* pin_name,
                const char* role_name,
                DatasetSourceRef& output) {
                bool has_connection = false;
                bool has_multiple_sources = false;
                bool needs_run = false;
                const auto* source = FindDatasetSourceConnectedToSplitInput(
                    nodes, links, *role_split, pin_name,
                    &has_connection, &has_multiple_sources, &needs_run);
                // A supplied input goes through the Training branch's steps,
                // fitted on the Train rows (TOFIX178 S0-g4); steps of its
                // own would not run. The Quality Analyzer (it filters image
                // files) may stay.
                bool own_steps = needs_run, filters_files = false;
                if (const auto* pin = FindInputPinByName(*role_split, pin_name)) {
                    int at = -1;
                    for (const auto& link : links)
                        if (link.to_node == role_split->id && link.to_pin == pin->id) at = link.from_node;
                    std::unordered_set<int> seen;
                    while (at >= 0 && seen.insert(at).second) {
                        const gui::MLNode* node = FindNodeById(at, nodes);
                        if (!node || IsDatasetSourceType(node->type)) break;
                        if (ReadsMediaFiles(*node, nodes, links)) filters_files |= node->type == gui::NodeType::FilterRows;
                        else if (node->type != gui::NodeType::QualityAnalyzer) own_steps = true;
                        int next = -1;
                        for (const auto& link : links)
                            if (link.to_node == at) next = link.from_node;
                        at = next;
                    }
                }
                if (filters_files && !own_steps) {
                    AddIssue(config, IssueLevel::Error,
                             std::string(role_name) +
                                 " input is read whole, so a Row Filter before it leaves nothing out: connect its Data "
                                 "Input to the Data Split directly, and take the files you do not want out of its folder",
                             role_split->id, role_split->name,
                             errors::Compiler::InvalidConnectivity);
                    return;
                }
                if (own_steps) {
                    AddIssue(config, IssueLevel::Error,
                             std::string(role_name) +
                                 " input goes through the Training branch's steps (they learn from the "
                                 "Train rows and transform its rows too); connect its Data Input to the "
                                 "Data Split directly",
                             role_split->id, role_split->name,
                             errors::Compiler::InvalidConnectivity);
                    return;
                }
                if (has_multiple_sources) {
                    AddIssue(config, IssueLevel::Error,
                             std::string("Data Split '") + pin_name +
                                 "' accepts exactly one Dataset source",
                             role_split->id, role_split->name,
                             errors::Compiler::InvalidConnectivity);
                    return;
                }
                if (has_connection && !source) {
                    AddIssue(config, IssueLevel::Error,
                             std::string(role_name) +
                                 " role must originate from one Data Input "
                                 "Dataset output",
                             role_split->id, role_split->name,
                             errors::Compiler::InvalidConnectivity);
                    return;
                }
                if (source) {
                    output = DatasetSourceFromNode(
                        *source, /*externally_supplied=*/true);
                }
            };
            resolve_optional_role(
                "Validation Dataset", "Validation", config.dataset_roles.dev);
            resolve_optional_role(
                "Test Dataset", "Test", config.dataset_roles.test);

            // The Training branch's steps learn from its Train rows; one that
            // learns from every row also learns from the Validation and Test
            // rows (TOFIX178 S0-g5).
            if (const auto* pin = FindInputPinByName(*role_split, "Training Dataset")) {
                std::vector<int> pending;
                for (const auto& link : links)
                    if (link.to_node == role_split->id && link.to_pin == pin->id) pending.push_back(link.from_node);
                std::unordered_set<int> seen;
                while (!pending.empty()) {
                    const int at = pending.back();
                    pending.pop_back();
                    if (!seen.insert(at).second) continue;
                    const gui::MLNode* node = FindNodeById(at, nodes);
                    if (!node || IsDatasetSourceType(node->type)) continue;
                    if (PipelineStepLearnsFromEveryRow(node->type)) {
                        AddIssue(config, IssueLevel::Warning,
                                 "'" + node->name + "' learns from every row before the Data Split, the "
                                 "Validation and Test rows too (it cannot learn from the Train rows only yet), "
                                 "so their scores read better than new data would",
                                 node->id, node->name, errors::Compiler::LearnsFromEveryRow);
                    }
                    for (const auto& link : links)
                        if (link.to_node == at) pending.push_back(link.from_node);
                }
            }
        }

        for (const auto& node : nodes) {
            if (!IsDatasetSourceType(node.type)) continue;
            const std::string legacy_role = DatasetRoleFromNode(node);
            if (legacy_role.empty()) continue;
            AddIssue(
                config,
                IssueLevel::Info,
                "Legacy Data Input dataset_role='" + legacy_role +
                    "' is ignored. Dataset roles are assigned by the named "
                    "Training/Validation/Test inputs on Data Split.",
                node.id,
                node.name);
        }

        // === New error checks tied to the dataset node ===
        //
        // Registry is the source of truth for "is data loaded", NOT the
        // `data_loaded` param hint on the node. The hint is cached dialog
        // state that can go stale when an async Apply completes after the
        // dialog has already closed — PollAsyncLoadResult only runs while
        // the dialog is visible, so the provisional "false" that Apply
        // sets before launching the worker gets stuck. This mirrors the
        // DataInputDialog constructor's design, which probes the registry
        // directly instead of trusting the param hint (see CLAUDE.md under
        // "Async load + UX").
        //
        // The decision matrix is:
        //   in_registry=yes → data is loaded, proceed (ignore stale hint)
        //   in_registry=no, dataset_name empty → never-applied, block
        //   in_registry=no, dataset_name set, hint=true → registry wiped,
        //     "re-apply" error
        //   in_registry=no, dataset_name set, hint=false → never-applied
        //     (or async still running at compile time), block
        const std::string loaded_param = dataset_node->parameters.count("data_loaded")
            ? dataset_node->parameters.at("data_loaded")
            : std::string("false");

        // Registry probe via the loader factory. Each loader checks its
        // own registry map (tabular: Arrow+Parquet, image/audio/text:
        // their entries). GetByRegisteredDataset returns non-null iff
        // ANY loader claims the name — same semantics as the 5-way OR
        // this replaces.
        const bool in_registry = GraphDatasetIsRegistered(config.dataset_name);

        if (in_registry) {
            // Data IS loaded, regardless of the hint. Log when we had to
            // override a stale hint so it's traceable at training time.
            if (loaded_param != "true") {
                CYXWIZ_BUILDER_INFO("GraphCompiler: dataset '{}' found in registry "
                             "despite data_loaded='{}' hint (stale from "
                             "async Apply after dialog close) - proceeding",
                             config.dataset_name, loaded_param);
            }
        } else if (allow_unloaded_data) {
            CYXWIZ_BUILDER_INFO("GraphCompiler: dataset '{}' not in registry, but "
                         "compile is running in deployment mode - skipping "
                         "data_loaded validation",
                         config.dataset_name);
        } else if (config.dataset_name.empty()) {
            if (loaded_param == "true") {
                AddIssue(config, IssueLevel::Error,
                         "Data marked loaded but no dataset_name parameter set",
                         dataset_node->id, dataset_node->name);
            } else {
                AddIssue(config, IssueLevel::Error,
                         "Data is not loaded - open the node and click Apply",
                         dataset_node->id, dataset_node->name, errors::Compiler::DataNotLoaded);
            }
        } else {
            // dataset_name is set but registry has nothing under it.
            if (loaded_param == "true") {
                AddIssue(config, IssueLevel::Error,
                         "Dataset '" + config.dataset_name +
                         "' is marked loaded but missing from registry - "
                         "re-apply the DataInput node",
                         dataset_node->id, dataset_node->name);
            } else {
                AddIssue(config, IssueLevel::Error,
                         "Data is not loaded - open the node and click Apply",
                         dataset_node->id, dataset_node->name, errors::Compiler::DataNotLoaded);
            }
        }

        // Check 3: label column. Required for tabular supervised training,
        // but image / audio / text datasets get labels from folder
        // structure or an explicit dialog column, not from a flag on
        // the DataInput node — don't emit a misleading warning for them.
        // Each loader reports LabelsFromStructure() — Tabular returns
        // false; Image/Audio/Text return true.
        auto cat_it_lbl = dataset_node->parameters.find("file_category");
        const std::string cat_str = (cat_it_lbl != dataset_node->parameters.end())
            ? cat_it_lbl->second : std::string();
        const std::string requested_label_col = RequestedLabelColumn(*dataset_node, nodes, data_path);

        std::shared_ptr<arrow::Schema> tabular_schema;
        if (auto arrow_dataset = GraphArrowDataset(config.dataset_name)) {
            tabular_schema = arrow_dataset->GetSchema();
        } else if (auto parquet_dataset = GraphParquetDataset(config.dataset_name)) {
            tabular_schema = parquet_dataset->GetSchema();
        }

        // The label is the column the user chose. No choice ("(none)" in the
        // Data Input, saved as an empty label_column) is no label: a column is
        // never picked by its name (it once was, so an unlabelled table with a
        // measurement `y` trained to predict `y` and lost it as an input).
        const int resolved_label_index = tabular_schema && !requested_label_col.empty()
            ? tabular_schema->GetFieldIndex(requested_label_col)
            : -1;
        const std::string resolved_label_col = resolved_label_index >= 0
            ? tabular_schema->field(resolved_label_index)->name()
            : std::string{};
        config.dataset_roles.train.label_column = resolved_label_col;

        // The Event column (TOFIX269 269.1), beside the label: a time-to-event
        // loss reads the label as the time and this column as the event
        // (ResolveTimeToEventTarget). The Data Split's wins, as its Label
        // column does.
        config.target.event_column = RequestedEventColumn(*dataset_node, nodes, data_path);

        // The Data Input's column roles (TOFIX129 D7a G1, written by Explore >
        // Profile as `column_roles`: {"column": "id" | "group" | "weight" |
        // "ignore" | ...}): ID, Group, Weight and Ignore keep their column out
        // of the features (dataset_contract.h IsFeatureRole). The label stays
        // whatever its role says.
        config.excluded_feature_columns.clear();
        {
            bool roles_readable = true;
            const auto roled_out = RoleKeptOutColumns(*dataset_node, resolved_label_col, &roles_readable);
            if (roles_readable) {
                std::vector<std::string> kept_out;
                for (const auto& [column, id] : roled_out) {
                    config.excluded_feature_columns.push_back(column);
                    kept_out.push_back(column + " (" + id + ")");
                    // The loss weighs no rows by it (TOFIX242 2.1g, F1): say
                    // so, not only that it is kept out of the features, unless
                    // the Data Loader draws its rows by it.
                    const bool draws_by_it = std::any_of(nodes.begin(), nodes.end(), [&column](const gui::MLNode& node) {
                        const auto drawn = node.parameters.find(loader_keys::kWeightColumn);
                        return node.type == gui::NodeType::DataLoader && drawn != node.parameters.end() &&
                               drawn->second == column;
                    });
                    if (id == "weight" && !draws_by_it)
                        AddIssue(config, IssueLevel::Warning,
                                 "The Weight column '" + column + "' is not used in training yet: it is kept out of "
                                 "the features and every row counts the same in the loss and the metrics. To draw rows "
                                 "by it, choose it as the Data Loader's Weight column",
                                 dataset_node->id, dataset_node->name, errors::Compiler::WeightColumnUnused);
                }
                if (!kept_out.empty()) {
                    std::string list;
                    for (const auto& item : kept_out) list += (list.empty() ? "" : ", ") + item;
                    AddIssue(config, IssueLevel::Info,
                             "Column roles keep " + std::to_string(kept_out.size()) + " column(s) out of the features: " + list,
                             dataset_node->id, dataset_node->name, errors::Compiler::ColumnRolesKeepOut);
                }
            } else {
                AddIssue(config, IssueLevel::Warning,
                         "'" + dataset_node->name + "' has column roles that could not be read (column_roles is not a JSON object); "
                         "every numeric column is a feature",
                         dataset_node->id, dataset_node->name, errors::Compiler::InvalidParameter);
            }
        }
        KeepOutWeightColumn(run_loader, resolved_label_col, config.excluded_feature_columns);

        // The Data Loader's saved pins. A first loss that learns another pin
        // than the label's needs no label.
        const bool files = GraphCategoryLabelsFromStructure(cat_str);
        // The step that makes what the model reads of a table's texts, or the
        // Data Input for tagged sentences.
        const auto text_step = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
            return ContainsWhenFiltered(training_path_ids, node.id) && MakesNumbersOfText(node.type);
        });
        const gui::MLNode* makes_data = IsSequenceTaggingCategory(cat_str) ? dataset_node : text_step != nodes.end() ? &*text_step : nullptr;
        if (run_loader && !gui::IsPairedSpeechDataInput(*dataset_node))
            saved_pins = ReadSavedPins(links, *dataset_node, *run_loader, loss_node, makes_data, tabular_schema, files, config);
        const bool answers_are_pins = saved_pins.named && !saved_pins.answers_are_labels;
        // Losses whose Targets take the Data come after those on the Labels,
        // which the run's own numbers are of; with none of those it needs no label.
        if (run_loader && !saved_pins.named && !gui::IsPairedSpeechDataInput(*dataset_node))
            own_input = FindDataAsAnswer(*run_loader, saved_pins, nodes, links, model_kinds);
        if (own_input) {
            std::stable_partition(loss_nodes.begin(), loss_nodes.end(),
                                  [&](const gui::MLNode* loss) { return !own_input.Has(loss->id); });
            loss_node = loss_nodes.front();
            if (own_input.Has(loss_node->id) && !config.sequence_batch.enabled && config.target.value_kind != TargetValueKind::TokenIds)
                NeedNoLabel(*run_loader, requested_label_col, config);
        }
        const bool no_label = config.target.origin == TargetOrigin::Input;
        const bool labels_from_structure = files || answers_are_pins || no_label;
        no_shares_to_keep = !files && (answers_are_pins || no_label) && resolved_label_col.empty();

        if (!config.target.IsGeneratedByGraph() && !no_label) {
            if (!resolved_label_col.empty() && !answers_are_pins) {
                config.target.origin = TargetOrigin::DatasetColumn;
                config.target.producer_node_id = dataset_node->id;
                config.target.producer_node_name = dataset_node->name;
                config.target.primary_column = resolved_label_col;
                config.target.width = 1;
            } else if (labels_from_structure) {
                config.target.origin = TargetOrigin::DatasetStructure;
                config.target.producer_node_id = dataset_node->id;
                config.target.producer_node_name = dataset_node->name;
                config.target.width = 1;
            }
        }

        if (!requested_label_col.empty() && tabular_schema &&
            resolved_label_index < 0 && !labels_from_structure &&
            config.training_data_needs_pipeline_run &&
            !config.target.IsGeneratedByGraph()) {
            // A SQL / Rename / Math Formula step before the Split can make the
            // label column (TOFIX178 S0-e): training checks it on their result.
            config.dataset_roles.train.label_column = requested_label_col;
            config.target.origin = TargetOrigin::DatasetColumn;
            config.target.producer_node_id = dataset_node->id;
            config.target.producer_node_name = dataset_node->name;
            config.target.primary_column = requested_label_col;
            config.target.width = 1;
            AddIssue(config, IssueLevel::Warning,
                     "Label column '" + requested_label_col + "' is not in '" + config.dataset_name +
                         "'; the steps before the Data Split must make it (checked when they run)",
                     dataset_node->id, dataset_node->name);
        } else if (!requested_label_col.empty() && tabular_schema &&
            resolved_label_index < 0 && !labels_from_structure) {
            if (config.target.IsGeneratedByGraph()) {
                AddIssue(config, IssueLevel::Warning,
                         "Selected source label column '" + requested_label_col +
                             "' is not present in registered dataset '" +
                             config.dataset_name + "', but it is not used because "
                             "node '" + config.target.producer_node_name +
                             "' generates the objective targets",
                         dataset_node->id, dataset_node->name);
            } else {
                AddIssue(config,
                         config.target.required_by_objective
                             ? IssueLevel::Error
                             : IssueLevel::Warning,
                         "Selected label column '" + requested_label_col +
                             "' is not present in registered dataset '" +
                             config.dataset_name + "'",
                         dataset_node->id, dataset_node->name,
                         config.target.required_by_objective
                             ? errors::Data::RequiredLabelColumnMissing
                             : "");
            }
        } else if (requested_label_col.empty() && !labels_from_structure &&
                   config.target.required_by_objective &&
                   !config.target.IsResolved()) {
            // A loss needs a target and the graph names none: the fix is the
            // user's choice, never a column picked by its name. Without a
            // table to read here (not loaded, or data that is not a table)
            // it only warns.
            const IssueLevel level = tabular_schema
                ? IssueLevel::Error
                : IssueLevel::Warning;
            AddIssue(config, level,
                     "The loss needs a label and '" + dataset_node->name +
                         "' has none: pick a Label column on the Data Input, or on the Data Split "
                         "(its Label column wins)",
                     dataset_node->id, dataset_node->name,
                     tabular_schema
                         ? errors::Data::RequiredLabelColumnMissing
                         : "");
        }

        const auto shape_param = dataset_node->parameters.find("shape");
        if (shape_param != dataset_node->parameters.end() &&
            !ParseDataInputShape(shape_param->second, config.input_shape)) {
            AddIssue(config, IssueLevel::Error, "Data Input shape requires non-negative integer dimensions in range",
                     dataset_node->id, dataset_node->name, errors::Compiler::TensorShapeMismatch);
            return config;
        }

        // Calculate input size. Plain datasets use flattened feature width.
        // Sequence language-model datasets keep input_size as per-token
        // feature width while input_shape preserves [seq_len, features] for
        // downstream sequence wrappers such as TimeDistributed.
        const bool sequence_lm_input =
            ParseBoolParam(dataset_node->parameters,
                           "create_causal_lm_targets",
                           false) ||
            ParseBoolParam(dataset_node->parameters,
                           "sequence_create_causal_lm_targets",
                           false);
        if (sequence_lm_input && !config.input_shape.empty()) {
            size_t sequence_length = 0;
            try {
                sequence_length = static_cast<size_t>(DataInputSequenceLength(*dataset_node).value_or(0));
            } catch (const std::invalid_argument& error) {
                AddIssue(config, IssueLevel::Error, error.what(), dataset_node->id, dataset_node->name,
                         errors::Compiler::InvalidParameter);
                return config;
            }
            if (config.input_shape.size() == 1 && sequence_length > 0) {
                const size_t feature_width = config.input_shape[0];
                config.input_shape = {sequence_length, feature_width};
                config.input_size = feature_width;
            } else if (config.input_shape.size() >= 2) {
                config.input_size = config.input_shape.back();
            } else {
                config.input_size = config.input_shape[0];
            }
        } else {
            try {
                config.input_size = ShapeElementCount(config.input_shape);
            } catch (const std::overflow_error&) {
                AddIssue(config, IssueLevel::Error, "Data Input shape element count overflows size_t",
                         dataset_node->id, dataset_node->name, errors::Compiler::TensorShapeMismatch);
                return config;
            }
        }

        // Tabular Data Input nodes do not need a manually-entered shape.
        // Derive the exact feature width from the same numeric-column
        // contract used by Arrow batchers. This prevents a silent
        // Linear(1, ...) fallback followed by a native dimension mismatch
        // when the first real batch contains many columns.
        // A TimeSeriesWindow on the training path builds the features from
        // the value column itself (input_width past values; its width is set
        // below), so a series with only a date and its value has no other
        // feature column to find (the airline starter was refused here).
        const bool windowed_series = std::any_of(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
            return node.type == gui::NodeType::TimeSeriesWindow && ContainsWhenFiltered(training_path_ids, node.id);
        });
        // Text gets its features from the Text Tokenizer or a vectorizer, not
        // from the raw table's number columns (its label resolved since the
        // text label fix, TOFIX242 2.7c).
        if (tabular_schema && config.input_shape.empty() && !saved_pins.named &&
            (resolved_label_index >= 0 || no_label) && !windowed_series && cat_str != "text") {
            // The run's time-to-event loss reads the event column as a
            // target, not a feature, as the batchers do (TrainingTargetColumns).
            std::vector<int> target_indices;
            if (resolved_label_index >= 0) target_indices.push_back(resolved_label_index);
            if (!config.target.event_column.empty() && loss_node && IsTimeToEventLossType(loss_node->type)) {
                const int event_index = tabular_schema->GetFieldIndex(config.target.event_column);
                if (event_index >= 0 && event_index != resolved_label_index) target_indices.push_back(event_index);
            }
            const size_t feature_count = NumericBatchFeatureColumnNames(
                tabular_schema, target_indices, {}, config.excluded_feature_columns).size();
            if (feature_count == 0) {
                AddIssue(config, IssueLevel::Error,
                         "Registered dataset '" + config.dataset_name +
                             "' has no numeric feature columns" +
                             (resolved_label_col.empty() ? std::string() : " after excluding label column '" + resolved_label_col + "'") +
                             (config.excluded_feature_columns.empty() ? "" : " and the columns its roles keep out"),
                         dataset_node->id, dataset_node->name,
                         errors::Data::ColumnTypeMismatch);
            } else {
                config.input_shape = {feature_count};
                config.input_size = feature_count;
                CYXWIZ_BUILDER_INFO(
                    "GraphCompiler: derived tabular input width {} from "
                    "dataset '{}' ({})",
                    feature_count, config.dataset_name,
                    resolved_label_col.empty() ? std::string("no label column")
                                               : "label column '" + resolved_label_col + "'");
            }
        }
    }

    // Extract split ratios from the DataSplit node on the selected data path.
    if (const gui::MLNode* split_node = FindFirstReachableNodeOfType(
            nodes, data_path, gui::NodeType::DataSplit)) {
        config.has_data_split = true;
        config.data_split_node_id = split_node->id;
        AddIssue(config,
                 IssueLevel::Info,
                 "Data Split resolves its named Dataset inputs into one "
                 "Train/Validation/Test partition contract for Data Loader.",
                 split_node->id,
                 split_node->name);
        ReadDataSplitParameters(*split_node, config);
        // Nothing to keep the shares of: a run without a label draws its rows
        // as one.
        if (config.stratified && no_shares_to_keep && !config.dataset_roles.policy.whole_classes) {
            config.stratified = false;
            AddIssue(config, IssueLevel::Info,
                     "'" + split_node->name + "' keeps each class's share in Train, Validation and Test (Stratified), and the data has no Label column: "
                     "the rows are divided as they come from the seed.",
                     split_node->id, split_node->name);
        }
    }
    if (config.has_data_split &&
        (config.dataset_roles.dev.IsSupplied() ||
         config.dataset_roles.test.IsSupplied())) {
        if (config.dataset_roles.dev.IsSupplied()) {
            config.val_ratio = 0.0f;
        }
        if (config.dataset_roles.test.IsSupplied()) {
            config.test_ratio = 0.0f;
        }
        config.train_ratio =
            std::max(0.0f, 1.0f - config.val_ratio - config.test_ratio);
        CYXWIZ_BUILDER_INFO(
            "GraphCompiler: resolved supplied dataset roles - "
            "derived train={:.2f}, val={:.2f}, test={:.2f}; "
            "external dev={}, external test={}",
            config.train_ratio, config.val_ratio, config.test_ratio,
            config.dataset_roles.dev.IsSupplied(),
            config.dataset_roles.test.IsSupplied());
    }
    if (config.has_data_split) {
        CYXWIZ_BUILDER_INFO("GraphCompiler: DataSplit node found - train={:.2f}, val={:.2f}, test={:.2f}, seed={}, stratified={}, shuffle={}",
                     config.train_ratio, config.val_ratio, config.test_ratio,
                     config.split_seed, config.stratified, config.dataset_roles.policy.shuffle);
    } else {
        // No Data Split: the same seeded rule at the default shares, shuffled
        // (the rows once kept their file order, so a file sorted by class
        // validated on one class).
        CYXWIZ_BUILDER_INFO("GraphCompiler: No DataSplit node - using defaults (train={:.2f}, val={:.2f}, test={:.2f}, "
                            "seed={}, shuffled)",
                     config.train_ratio, config.val_ratio, config.test_ratio, config.split_seed);
    }

    // Extract training-loop config from DataLoader node if present.
    // DataLoader owns batch_size / epochs / shuffle / drop_last / num_workers —
    // all the "how do I iterate training" hyperparameters.
    if (const gui::MLNode* loader_node = FindFirstReachableNodeOfType(
            nodes, data_path, gui::NodeType::DataLoader)) {
        config.has_data_loader = true;
        if (const auto seed = loader_node->parameters.find("model_seed");
            seed != loader_node->parameters.end()) {
            try {
                config.model_seed = ParseModelRandomSeed(seed->second);
            } catch (const std::exception& error) {
                AddIssue(config, IssueLevel::Error, error.what(), loader_node->id, loader_node->name);
            }
        }
        CYXWIZ_BUILDER_INFO("GraphCompiler: Model RNG seed={} (-1 means unset)", config.model_seed);
        try {
            if (loader_node->parameters.count("batch_size"))
                config.batch_size = std::stoi(loader_node->parameters.at("batch_size"));
            if (loader_node->parameters.count("epochs"))
                config.epochs = std::stoi(loader_node->parameters.at("epochs"));
            if (loader_node->parameters.count("shuffle"))
                config.shuffle = (loader_node->parameters.at("shuffle") == "true");
            if (loader_node->parameters.count("drop_last"))
                config.drop_last = (loader_node->parameters.at("drop_last") == "true");
            if (loader_node->parameters.count("num_workers"))
                config.num_workers = std::stoi(loader_node->parameters.at("num_workers"));
            const int requested_workers = config.num_workers;
            config.loader_workers_requested = requested_workers;
            config.num_workers = ClampNumWorkersToPlatform(config.num_workers);
            if (config.num_workers != requested_workers) {
                spdlog::warn("GraphCompiler: clamping DataLoader num_workers from {} to {} based on platform",
                             requested_workers, config.num_workers);
            }
            if (loader_node->parameters.count("prefetch_factor")) {
                config.prefetch_factor = std::max(0, std::stoi(loader_node->parameters.at("prefetch_factor")));
                CYXWIZ_BUILDER_INFO("GraphCompiler: DataLoader prefetch_factor={}: so many batches are made ahead on a "
                             "thread of their own; num_workers={}: a table's rows are converted on so many "
                             "threads, files decoded on them once (0: every core)",
                             config.prefetch_factor, config.num_workers);
            }
            if (loader_node->parameters.count("log_interval"))
                config.log_interval = std::max(0, std::stoi(loader_node->parameters.at("log_interval")));
            if (loader_node->parameters.count("validation_freq"))
                config.validation_freq = std::max(1, std::stoi(loader_node->parameters.at("validation_freq")));
            if (loader_node->parameters.count("seed"))
                config.dataloader_seed = std::max(0, std::stoi(loader_node->parameters.at("seed")));
            if (loader_node->parameters.count(
                    training_contract::kGradientAccumulationStepsKey)) {
                config.grad_accum_steps =
                    training_contract::ClampGradientAccumulationSteps(
                        std::stoi(loader_node->parameters.at(
                            training_contract::kGradientAccumulationStepsKey)));
            }
            if (loader_node->parameters.count("balance_classes"))
                config.balance_classes =
                    IsTruthyParameterValue(loader_node->parameters.at("balance_classes"));
            if (loader_node->parameters.count("balance_mode")) {
                config.balance_mode =
                    ToLowerAscii(loader_node->parameters.at("balance_mode"));
                if (config.balance_mode == "weighted sampler") {
                    config.balance_mode = "weighted_sampler";
                }
            }
            if (loader_node->parameters.count("weighted_sampler") &&
                IsTruthyParameterValue(loader_node->parameters.at("weighted_sampler"))) {
                config.balance_classes = true;
                config.balance_mode = "weighted_sampler";
            }
            if (loader_node->parameters.count("oversample") &&
                IsTruthyParameterValue(loader_node->parameters.at("oversample"))) {
                config.balance_classes = true;
                config.balance_mode = "oversample";
            }
            if (loader_node->parameters.count("undersample") &&
                IsTruthyParameterValue(loader_node->parameters.at("undersample"))) {
                config.balance_classes = true;
                config.balance_mode = "undersample";
            }
            if (loader_node->parameters.count("balance_target"))
                config.balance_target =
                    ToLowerAscii(loader_node->parameters.at("balance_target"));
            if (loader_node->parameters.count("balance_seed"))
                config.balance_seed = std::max(
                    0, std::stoi(loader_node->parameters.at("balance_seed")));
            if (config.balance_classes &&
                (config.balance_mode.empty() || config.balance_mode == "none")) {
                config.balance_mode = "oversample";
            }
            config.pin_memory_transfer.node_id = loader_node->id;
            config.pin_memory_transfer.node_name = loader_node->name;
            config.pin_memory_transfer.batch_size = config.batch_size;
            if (loader_node->parameters.count("pin_memory") &&
                loader_node->parameters.at("pin_memory") == "true") {
                config.pin_memory_transfer.requested = true;
            }
            if (loader_node->parameters.count("save_best_checkpoint"))
                config.save_best_checkpoint = (loader_node->parameters.at("save_best_checkpoint") == "true");
            if (loader_node->parameters.count("early_stopping_patience"))
                config.early_stopping_patience = std::stoi(loader_node->parameters.at("early_stopping_patience"));
            if (loader_node->parameters.count("checkpoint_dir"))
                config.checkpoint_dir = loader_node->parameters.at("checkpoint_dir");
            if (loader_node->parameters.count("keep_resume_checkpoints"))
                config.keep_resume_checkpoints =
                    std::clamp(std::stoi(loader_node->parameters.at("keep_resume_checkpoints")), 0, 100);
            if (loader_node->parameters.count("resume_checkpoint_every_minutes"))
                config.resume_checkpoint_every_minutes =
                    std::clamp(std::stoi(loader_node->parameters.at("resume_checkpoint_every_minutes")), 0, 1440);
            if (loader_node->parameters.count("initialize_from_checkpoint"))
                config.initialize_from_checkpoint = loader_node->parameters.at("initialize_from_checkpoint");
            if (loader_node->parameters.count("initialize_from_weights_file"))
                config.initialize_from_weights_file = loader_node->parameters.at("initialize_from_weights_file");
        } catch (const std::exception& e) {
            spdlog::warn("GraphCompiler: DataLoader param parse error ({}) - using defaults", e.what());
        }
        // After the ones above, which skip the rest at the first that is no number.
        std::string refusal;
        config.loader = ReadLoaderSettings(loader_node->parameters, refusal);
        if (refusal.empty())
            refusal = LoaderSettingsConflict(config.loader, config.balance_classes, config.batch_size);
        if (!refusal.empty())
            AddIssue(config, IssueLevel::Error, refusal, loader_node->id, loader_node->name);
    }
    if (config.has_data_loader) {
        CYXWIZ_BUILDER_INFO("GraphCompiler: DataLoader node found - batch_size={}, epochs={}, shuffle={}, drop_last={}, num_workers={}, prefetch_factor={}, log_interval={}, validation_freq={}, seed={}, grad_accum_steps={}, balance_classes={}, balance_mode='{}', balance_target='{}', balance_seed={}, save_best_checkpoint={}, early_stopping_patience={}, checkpoint_dir='{}'",
                     config.batch_size, config.epochs, config.shuffle, config.drop_last, config.num_workers, config.prefetch_factor,
                     config.log_interval, config.validation_freq, config.dataloader_seed,
                     config.grad_accum_steps, config.balance_classes,
                     config.balance_mode, config.balance_target,
                     config.balance_seed, config.save_best_checkpoint, config.early_stopping_patience,
                     config.checkpoint_dir);
        if (config.num_workers > 0) {
            CYXWIZ_BUILDER_INFO("GraphCompiler: num_workers={} will be forwarded to supported batchers",
                         config.num_workers);
        }
    } else {
        CYXWIZ_BUILDER_INFO("GraphCompiler: No DataLoader node - using defaults (batch_size=32, epochs=10, shuffle=true, drop_last=false, log_interval=10, validation_freq=1, seed=42, grad_accum_steps=1)");
    }

    if (loss_node) {
        const auto loss_reachable = CollectReachableNodeIds(loss_node->id, links);
        if (const gui::MLNode* path_optimizer_node =
                FindFirstOptimizerNodeInSet(nodes, loss_reachable)) {
            optimizer_node = path_optimizer_node;
        }
    }
    ExtractSequenceBatchContract(nodes, training_path_ids, config);
    // One ignore index (TOFIX223 0.19, audit TXT-02; token tagging too since
    // TOFIX242 2.4f): the loss skips its ignore_index (Cross Entropy, NLL,
    // Preference Loss), so the batcher fills the padded tags and the positions
    // without a next token with that id, and the metrics leave it out. The NER Sequence Builder's
    // or the Data Loader's own value gives way to the loss's: two values left
    // the padding a target of the loss (-1 against -100 was refused at the
    // first batch; with ignore_index 0, padded LM positions were class -100).
    if (loss_node &&
        (loss_node->type == gui::NodeType::CrossEntropyLoss || loss_node->type == gui::NodeType::NLLLoss ||
         loss_node->type == gui::NodeType::PreferencePairLoss)) {
        const auto it = loss_node->parameters.find("ignore_index");
        if (it != loss_node->parameters.end() && !it->second.empty()) {
            try {
                const int loss_ignore = ParseLossIgnoreIndex(it->second);
                auto& sequence = config.sequence_batch;
                const int contract =
                    sequence.create_causal_lm_targets ? sequence.target_ignore_index : sequence.ignore_index;
                if (sequence.enabled && loss_ignore != contract) {
                    spdlog::info("GraphCompiler: padded {} use the loss's ignore_index {} (not {})",
                                 sequence.create_causal_lm_targets ? "language-model targets" : "tags", loss_ignore,
                                 contract);
                }
                sequence.ignore_index = loss_ignore;
                sequence.target_ignore_index = loss_ignore;
            } catch (const std::invalid_argument& error) {
                AddIssue(config, IssueLevel::Error, error.what(), loss_node->id, loss_node->name,
                         errors::Compiler::InvalidParameter);
            }
        }
    }
    // A token-tagging batch feeds [seq_len] ids per sample. When its contract
    // fixes the length, compiled layer shapes are per token from the start
    // (TOFIX123: the Properties panel shows these); the batcher still sets
    // the real length at launch.
    if (config.sequence_batch.enabled && config.input_shape.empty() &&
        config.sequence_batch.max_sequence_length > 0) {
        const auto length = static_cast<size_t>(config.sequence_batch.max_sequence_length);
        config.input_shape = {length};
        config.input_size = length;
    }
    ValidateTrainingPathImplementationStatus(nodes, links, training_path_ids, config);

    if (dataset_node) {
        config.data_source_node_id = dataset_node->id;
    }
    // The node whose pins carry the batch's parts (TOFIX251 251.13b): the Data
    // Loader the run batches by, when it gives the parts. The binding, the
    // plan, the shape walk and the unread feature node read them there.
    const gui::MLNode* field_node =
        saved_pins.named || (dataset_node && gui::IsPairedSpeechDataInput(*dataset_node) && run_loader && gui::HasSavedPins(*run_loader))
            ? run_loader
            : nullptr;
    if (field_node) config.field_node_id = field_node->id;
    ValidateDataLoaderParts(nodes, links, dataset_node, run_loader, field_node, config);
    if (loss_node) {
        config.loss_node_id = loss_node->id;
    }
    if (optimizer_node) {
        config.optimizer_node_id = optimizer_node->id;
    }

    // Phase 4 Time-Series detection. If the graph contains a
    // TimeSeriesWindow node, mark the config so the training dispatch
    // routes the Arrow batcher in regression mode (float labels, no
    // one-hot) and drives index selection from the __partition__ column
    // emitted by TimeSeriesSplitOperator. The downstream batcher is the
    // same ArrowDatasetBatcher used by tabular classification — only
    // the constructor args and the role transform's Float target form differ.
    //
    // Also override config.input_size to match the operator's
    // input_width. The raw CSV column count is meaningless once
    // TimeSeriesWindow materializes the table — the first Dense layer
    // receives `input_width` features (x_0..x_{input_width-1}), not
    // the original per-row scalar. Without this override
    // BuildSequentialFromConfig would construct Linear(1 -> hidden_units)
    // and crash at the first forward pass with a dimension mismatch.
    for (const auto& node : nodes) {
        if (node.type == gui::NodeType::TimeSeriesWindow &&
            ContainsWhenFiltered(training_path_ids, node.id)) {
            config.is_time_series = true;
            const auto fc = node.parameters.find("feature_cols");
            const size_t extra = fc == node.parameters.end() ? 0 : ParseColumnList(fc->second).size();
            TimeSeriesWindowDimensions dims;
            std::string error;
            if (!ResolveTimeSeriesWindowDimensions(node.parameters, extra, dims, error)) {
                AddIssue(config, IssueLevel::Error, error, node.id, node.name, errors::Compiler::InvalidParameter);
                break;
            }
            config.time_series_target_width = static_cast<size_t>(dims.labels);
            config.input_size = dims.features;
            config.input_shape = {dims.features};
            // TimeSeriesWindow emits one block per feature, torch [N, C, L].
            config.sequence_input_shape = {static_cast<size_t>(dims.steps), 1 + extra};
            CYXWIZ_BUILDER_INFO("GraphCompiler: TimeSeriesWindow found - regression mode, "
                         "input_size={} (input_width={} x num_features={}), "
                         "target_width={}",
                         config.input_size, dims.steps, 1 + extra,
                         config.time_series_target_width);
            break;
        }
    }
    FinalizeResolvedPartitionContract(config);
    if (dataset_node) {
        const auto arrow_table = GraphArrowDataset(config.dataset_name);
        const auto disk_table = arrow_table ? nullptr : GraphParquetDataset(config.dataset_name);
        const auto schema = arrow_table ? arrow_table->GetSchema() : disk_table ? disk_table->GetSchema() : nullptr;
        BindGroupColumn(*dataset_node, FindFirstReachableNodeOfType(nodes, data_path, gui::NodeType::DataSplit), config.target.primary_column, schema.get(), config);
    }

    // === Early domain detection ===
    // Shape inference below needs the dataset domain before it sees the
    // first model layer. Text graphs in particular use max_length as the
    // synthetic/debug input width; if this is left empty, Local Debug falls
    // back to [1] and Studio Debugger reports cosmetic shape mismatches.
    if (dataset_node) {
        auto cat_it = dataset_node->parameters.find("file_category");
        const std::string cat = (cat_it != dataset_node->parameters.end())
            ? cat_it->second : std::string();

        if (const auto domain = GraphCategoryPreprocessingDomain(cat)) {
            config.preprocessing_domain = *domain;
        }
        if (TableTokenizedOnTrainingPath(config.preprocessing_domain, nodes, training_path_ids)) {
            config.preprocessing_domain = PreprocessingDomain::Text;
        }
    }

    // Get topologically sorted node IDs
    ApplyImageInputShape(config);
    ApplyAudioWaveformShape(nodes, training_path_ids, purpose, config);

    // A paired speech model need not read the audio: a durations model reads
    // the text (TOFIX251 251.14, Q15 R1). With no feature node on the training
    // path, the one linked straight from the field node's Sound pin gives the
    // frames a run counts the durations in, read as a path node's below. It
    // joins neither the path nor the model, and a node after it is not read.
    // Two such nodes are refused: which one counts the frames is not clear.
    // A paired set is read as audio whatever the host's domain hook says, as
    // its refusal below is.
    bool unread_features_refused = false;
    if (field_node && !saved_pins.named) {  // those of a table's pins: CompilePins
        const std::vector<const gui::MLNode*> on_pin = FeatureNodesOnSoundPins(*field_node, nodes, links);
        const auto on_path = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
            return IsAudioFeatureNode(node.type) && ContainsWhenFiltered(training_path_ids, node.id);
        });
        std::vector<const gui::MLNode*> unread;
        for (const gui::MLNode* node : on_pin)
            if (!ContainsWhenFiltered(training_path_ids, node->id)) unread.push_back(node);
        if (on_path != nodes.end()) {
            for (const gui::MLNode* node : unread)
                AddIssue(config, IssueLevel::Warning,
                         "'" + node->name + "' is not read: the frames come from '" + on_path->name +
                             "', which the model reads. Remove it",
                         node->id, node->name, errors::Compiler::InvalidConnectivity);
        } else if (unread.size() == 1) {
            const gui::MLNode& feature = *unread.front();
            // Its frames are those of the recordings after the steps before it.
            const gui::NodeLink* recordings = LinkInto(feature, 0, links);
            for (size_t steps = 0; recordings && steps < nodes.size(); ++steps) {
                const gui::MLNode* before = FindNodeById(recordings->from_node, nodes);
                if (!before || !IsRecordingStepNode(before->type)) break;
                ExtractPreprocessing(*before, config);
                NoteLevelPlace(*before, nodes, links, config.audio_preprocessing);
                recordings = LinkInto(*before, 0, links);
            }
            ExtractPreprocessing(feature, config);
            ApplyAudioFeatureShape(feature, purpose, config);
            AddIssue(config, IssueLevel::Info,
                     "The model does not read '" + feature.name + "': its settings give each recording's frames, "
                     "which durations are counted in. Its output can stay unlinked",
                     feature.id, feature.name);
        } else if (unread.size() > 1) {
            std::string names;
            for (size_t i = 0; i < unread.size(); ++i)
                names += (i == 0 ? "" : i + 1 == unread.size() ? " and " : ", ") + ("'" + unread[i]->name + "'");
            AddIssue(config, IssueLevel::Error,
                     names + " are linked from the audio pin of '" + field_node->name + "', and the model reads " +
                         (unread.size() == 2 ? "neither" : "none of them") +
                         ": which one gives the frames durations are counted in is not clear. Keep one",
                     field_node->id, field_node->name, errors::Compiler::InvalidConnectivity);
            unread_features_refused = true;
        }
    }

    std::vector<int> sorted_ids = TopologicalSort(nodes, links);
    SuggestSparseFeatureOutput(config, nodes, links, training_path_ids, sorted_ids);
    ReportLegacyTextConfigNodes(config, nodes, links);
    const bool sparse_features = ValidateSparseFeatureTrainingContract(
        config, nodes, links, training_path_ids, sorted_ids);
    // Word and POS ids packed side by side are one pin's; parts with pins of
    // their own are joined as they come.
    const auto sequence_fusion =
        field_node ? std::nullopt : DetectSequenceFeatureFusion(nodes, links, training_path_ids, config);
    CollectGraphRuntimeOpNodeIds(
        nodes,
        links,
        sorted_ids,
        training_path_ids,
        sequence_fusion ? sequence_fusion->concat_node_id : -1,
        config);
    for (const int id : sorted_ids) {
        const gui::MLNode* node = FindNodeById(id, nodes);
        if (node &&
            (node->type == gui::NodeType::CrossAttention || node->type == gui::NodeType::LengthRegulator ||
             node->type == gui::NodeType::MonotonicAlignment || node->type == gui::NodeType::DurationAverage ||
             node->type == gui::NodeType::ApplyMask || node->type == gui::NodeType::PairedEmbeddings) &&
            ContainsWhenFiltered(training_path_ids, id)) {
            config.multi_input_layer_node_ids.push_back(id);
        }
    }
    // Every loss, in node id order (TOFIX251 251.15): its settings now, its
    // target part with the field binding, its prediction's width after the
    // shape walk. One plan head per loss.
    std::vector<int> loss_node_ids;
    config.losses.clear();
    for (const gui::MLNode* loss : loss_nodes) {
        loss_node_ids.push_back(loss->id);
        config.losses.push_back(CompiledLossOf(*loss));
    }
    config.graph_plan = BuildCompiledGraphPlan(
        nodes,
        links,
        sorted_ids,
        training_path_ids,
        config.data_source_node_id,
        loss_node_ids,
        config.optimizer_node_id);
    // A paired speech set's parts, each bound by its pin on the field node
    // (TOFIX251 251.13, 251.13b); the text and durations pins' sample shapes
    // for the walk below.
    std::map<int, std::vector<size_t>> field_start_shapes =
        CompileFieldBinding(nodes, links, dataset_node, field_node, config);
    // How long the texts are is not known without the set either (ApplyAudioStepWidth).
    if (purpose != Purpose::Training && !GraphAudioClipsOf(config.dataset_name))
        for (auto& [pin, shape] : field_start_shapes)
            if (!shape.empty()) shape.front() = 0;
    if (saved_pins.named)
        field_start_shapes = CompilePins(saved_pins, nodes, links, *dataset_node, *run_loader,
                                         model_kinds, training_path_ids,
                                         [this](const gui::MLNode& step, TrainingConfiguration& into) { ExtractPreprocessing(step, into); },
                                         purpose, config);
    // Or the sound itself beside a plain audio set's features (251.21d).
    field_start_shapes.merge(CompileSoundParts(nodes, links, config));
    CompilePitch(nodes, links, field_node, config);
    if (saved_pins.named) CheckCountedLists(nodes, config);
    BindMadeLossTargets(nodes, links, config);
    if (own_input) BindDataAsAnswer(own_input, *run_loader, *dataset_node, nodes, links, config);
    // A6 (TOFIX251 251.16a, a warning): an aligner whose Durations nothing
    // reads leads to no loss, so it is off the training path and the shape
    // walk never compiles it; checked here over every node.
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::MonotonicAlignment || node.outputs.empty()) continue;
        const int durations_pin = node.outputs.front().id;
        if (std::none_of(links.begin(), links.end(),
                         [durations_pin](const gui::NodeLink& link) { return link.from_pin == durations_pin; })) {
            AddIssue(config, IssueLevel::Warning,
                     "Monotonic Alignment '" + node.name +
                         "' finds durations that nothing reads: wire its Durations output to a Length Regulator.",
                     node.id, node.name, errors::Compiler::InvalidConnectivity);
        }
    }
    config.graph_plan.field_pins = config.fields;
    config.graph_plan.field_node_id = config.field_node_id;
    config.metric_learning_graph =
        AnalyzeMetricLearningGraphContract(config.graph_plan);
    config.bert_encoder_graph =
        AnalyzeBertEncoderGraphContract(config.graph_plan);
    for (const auto& blocker : config.bert_encoder_graph.blockers) {
        AddIssue(config,
                 IssueLevel::Error,
                 blocker,
                 -1,
                 "",
                 errors::Compiler::UnsupportedTrainingNode);
    }

    // The loss against the last op on the prediction path (TOFIX242 2.7a,
    // TRN-18): an activation the loss applies itself (a Softmax before Cross
    // Entropy / Focal, a Sigmoid before BCE with Logits) is left out of the
    // trained model; only that node, so a Softmax inside the model stays.
    // Several heads (TOFIX251 251.15): no node is left out (the check below
    // refuses such a last op by name).
    const LastPredictionOp last_prediction_op = config.graph_plan.heads.empty()
        ? LastPredictionOp{}
        : FindLastPredictionOp(config.graph_plan, config.graph_plan.heads.front());
    if (loss_node && loss_nodes.size() == 1 && LossAppliesLastOp(loss_node->type, last_prediction_op)) {
        config.output_activation_left_out_node_id = last_prediction_op.node_id;
    }

    // Log all nodes in the graph for debugging
    CYXWIZ_BUILDER_INFO("GraphCompiler: Processing {} nodes", sorted_ids.size());
    for (int node_id : sorted_ids) {
        const gui::MLNode* n = FindNodeById(node_id, nodes);
        if (n) {
            spdlog::debug("GraphCompiler: Node[{}] '{}' type={}", n->id, n->name, static_cast<int>(n->type));
        }
    }

    // Extract model layers and preprocessing in execution order
    std::vector<size_t> current_shape = config.input_shape;
    // Whether the shapes the data gives are known (no data source: as given).
    const bool data_loaded = !dataset_node || GraphDatasetIsRegistered(config.dataset_name);
    bool sequence_fusion_emitted = false;

    // A branched graph (TOFIX140 A2): every node takes the sample shape of the
    // pin that feeds it, not of the node before it in sort order.
    const bool branched = config.RunsOnGraphRuntime();
    auto& pin_shapes = config.output_pin_shapes;
    const auto source_shape = [&](const gui::MLNode& n, size_t input_index)
        -> const std::vector<size_t>* {
        if (n.inputs.size() <= input_index) return nullptr;
        for (const auto& link : links) {
            if (link.to_node == n.id && link.to_pin == n.inputs[input_index].id) {
                const auto found = pin_shapes.find(link.from_pin);
                return found != pin_shapes.end() ? &found->second : nullptr;
            }
        }
        return nullptr;
    };
    // On the field node (a paired speech set's Data Loader) the text and
    // durations pins keep their tokens and the speaker pin its one id per row,
    // whichever step records the node; its audio pin feeds the feature node.
    // The pins a sound itself leaves by keep its samples (251.21d).
    const auto record_outputs = [&](const gui::MLNode& n, const std::vector<size_t>& shape) {
        for (const auto& pin : n.outputs) {
            const auto part = field_start_shapes.find(pin.id);
            pin_shapes[pin.id] = part == field_start_shapes.end() ? shape : part->second;
        }
    };
    // The sample axis of a batched dim (dim 1 = the first sample axis).
    const auto sample_axis = [](int dim, size_t rank) -> std::optional<size_t> {
        const long long axis = dim > 0 ? dim - 1LL : static_cast<long long>(rank) + dim;
        if (dim == 0 || axis < 0 || axis >= static_cast<long long>(rank)) return std::nullopt;
        return static_cast<size_t>(axis);
    };

    for (int node_id : sorted_ids) {
        const gui::MLNode* node = FindNodeById(node_id, nodes);
        if (!node) continue;
        const bool is_execution_node =
            IsPreprocessing(node->type) ||
            IsModelLayer(node->type) ||
            IsActivation(node->type);
        if (is_execution_node &&
            !ContainsWhenFiltered(training_path_ids, node->id)) {
            spdlog::debug("GraphCompiler: Skipping node '{}' outside selected training path",
                          node->name);
            continue;
        }

        if (branched) {
            if (node->id == config.data_source_node_id || node->id == config.field_node_id) {
                record_outputs(*node, config.input_shape);
            } else if (const auto* fed = source_shape(*node, 0)) {
                current_shape = *fed;
            }
            // An Identity (a block's input) passes its shape on, so a merge
            // fed through it checks that shape (a residual Add of 32 and 64
            // channels compiled and failed at the first batch).
            if (node->type == gui::NodeType::Identity) record_outputs(*node, current_shape);
        }
        // Steps whose number is not known, [0, values] (ApplyAudioStepWidth): a
        // node that needs the number has no shape to work from.
        if (!current_shape.empty() && current_shape.front() == 0 &&
            (IsModelLayer(node->type) || IsActivation(node->type) || node->type == gui::NodeType::Split ||
             node->type == gui::NodeType::PluginCustom) &&
            !ReadsAnyStepCount(config, node->type, node->parameters))
            current_shape.clear();

        if (node->type == gui::NodeType::CrossAttention && branched) {
            // Query [Tq, E] over Key / Value [Tk, E] (TOFIX140 Group C).
            const char* names[] = {"Query", "Key", "Value"};
            const std::vector<size_t>* fed[3] = {source_shape(*node, 0), source_shape(*node, 1),
                                                 source_shape(*node, 2)};
            int embed_dim = 0;
            try {
                embed_dim = ReadAttentionNodeConfiguration(node->type, node->parameters).width;
            } catch (const std::invalid_argument& e) {
                AddIssue(config, IssueLevel::Error, e.what(), node->id, node->name, errors::Compiler::InvalidParameter);
            }
            bool ok = true;
            for (int i = 0; i < 3 && ok; ++i) {
                if (!fed[i]) {
                    AddIssue(config, IssueLevel::Error,
                             std::string("Cross Attention needs its ") + names[i] + " input connected",
                             node->id, node->name, errors::Compiler::InvalidConnectivity);
                    ok = false;
                } else if (fed[i]->size() != 2 || fed[i]->back() != static_cast<size_t>(embed_dim)) {
                    AddIssue(config, IssueLevel::Error,
                             std::string("Cross Attention ") + names[i] + " must be a [length, " +
                                 std::to_string(embed_dim) + "] sequence (embed_dim), got [" +
                                 ShapeListText(*fed[i]) + "]",
                             node->id, node->name, errors::Compiler::TensorShapeMismatch);
                    ok = false;
                }
            }
            if (ok && (*fed[1])[0] != (*fed[2])[0]) {
                AddIssue(config, IssueLevel::Error,
                         "Cross Attention Key and Value must have the same length, got " +
                             std::to_string((*fed[1])[0]) + " and " + std::to_string((*fed[2])[0]),
                         node->id, node->name, errors::Compiler::TensorShapeMismatch);
            }
        }

        if (node->type == gui::NodeType::Split) {
            // Only a Split the runtime-op pass accepted (valid parameters).
            if (std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(),
                          node->id) == config.graph_op_node_ids.end()) continue;
            std::vector<size_t> first = current_shape, second = current_shape;
            const int dim = spatial::ParseIntParam(node->parameters, "dim", 1);
            const int split_size = spatial::ParseIntParam(node->parameters, "split_size", 1);
            const auto axis = sample_axis(dim, current_shape.size());
            if (!axis) {
                AddIssue(config, IssueLevel::Error,
                         "Split dim " + std::to_string(dim) + " is outside the input [" +
                             ShapeListText(current_shape) + "]",
                         node->id, node->name, errors::Compiler::TensorShapeMismatch);
            } else if (current_shape[*axis] > static_cast<size_t>((std::numeric_limits<int>::max)())) {
                AddIssue(config, IssueLevel::Error, "Split dimension exceeds the native indexing range",
                         node->id, node->name, errors::Compiler::TensorShapeMismatch);
            } else if (split_size < 1 || static_cast<size_t>(split_size) >= current_shape[*axis]) {
                AddIssue(config, IssueLevel::Error,
                         "Split split_size " + std::to_string(split_size) +
                             " must be less than the split dimension's size " +
                             std::to_string(current_shape[*axis]) + ", so both outputs keep entries",
                         node->id, node->name, errors::Compiler::TensorShapeMismatch);
            } else {
                first[*axis] = static_cast<size_t>(split_size);
                second[*axis] = current_shape[*axis] - static_cast<size_t>(split_size);
            }
            if (node->outputs.size() == 2) {
                pin_shapes[node->outputs[0].id] = first;
                pin_shapes[node->outputs[1].id] = second;
            }
            config.graph_op_output_shapes[node->id] = {first, second};
            continue;
        }

        // The batch brings its values (CompilePitch): one a Mel frame. A Mel
        // the sort reaches after it is not known yet: 1 frame then (only the
        // summary shows it; no check reads this axis).
        if (node->type == gui::NodeType::Pitch) {
            const auto value = std::find_if(config.fields.begin(), config.fields.end(), [&](const CompiledFieldPin& f) { return f.node_id == node->id; });
            const CompiledFieldPin* sound = value == config.fields.end() ? nullptr : config.FieldNamed(value->made_of);
            size_t frames = sound && !sound->sample_shape.empty() ? sound->sample_shape.front() : 1;
            if (!saved_pins.named && config.audio_preprocessing.has_feature_node && !config.input_shape.empty()) frames = config.input_shape.front();
            record_outputs(*node, {frames, 1});
            continue;
        }

        // Handle preprocessing nodes
        if (IsPreprocessing(node->type)) {
            CYXWIZ_BUILDER_INFO("GraphCompiler: Found preprocessing node '{}' (type={})", node->name, static_cast<int>(node->type));
            // Each of them reads the clips' waveforms, so a second one would
            // not add to the first but replace it.
            // One draw per Train clip and step: a second node would replace
            // the first's settings.
            if (!saved_pins.named && node->type == gui::NodeType::AudioAugmentation && config.audio_preprocessing.has_augmentation) {
                AddIssue(config, IssueLevel::Error,
                         "'" + node->name + "': the graph has another Audio Augmentation node, and a run applies "
                         "one: keep one and set all its steps there",
                         node->id, node->name, errors::Compiler::InvalidConnectivity);
                continue;
            }
            if (!saved_pins.named && IsAudioFeatureNode(node->type) && config.audio_preprocessing.has_feature_node) {
                const gui::MLNode* first = FindNodeById(config.audio_preprocessing.feature_node_id, nodes);
                AddIssue(config, IssueLevel::Error,
                         "'" + node->name + "' and '" + (first ? first->name : std::string("another node")) +
                             "' both turn the clips into features, and the model reads one set of features: keep one "
                             "of them",
                         node->id, node->name, errors::Compiler::InvalidConnectivity);
                continue;
            }
            // The steps behind a pin are read with the pin (CompilePins).
            if (!saved_pins.named || !(IsPictureStepNode(node->type) || IsSoundStepNode(node->type))) ExtractPreprocessing(*node, config);
            ApplyTextInputShape(config);
            ApplyImageInputShape(config);
            ApplyAudioFeatureShape(*node, purpose, config);
            // After a pin with a name (a Normalize) the pin's own shape goes on.
            if (!saved_pins.named) current_shape = config.input_shape;
            if (branched) record_outputs(*node, current_shape);
            if (node->type == gui::NodeType::Normalize) {
                CYXWIZ_BUILDER_INFO("GraphCompiler: Normalization enabled - mean={}, std={}",
                             config.preprocessing.norm_mean, config.preprocessing.norm_std);
            }
            continue;
        }

        // The last activation the loss applies itself (an Info issue says so).
        if (node->id == config.output_activation_left_out_node_id) {
            continue;
        }

        if (IsGraphRuntimeFanInOp(node->type) &&
            HasConnectedInputAfterFirst(*node, links)) {
            if (branched && ContainsWhenFiltered(training_path_ids, node->id)) {
                // The merged sample shape: Concatenate adds along dim, Add /
                // Multiply / Average broadcast size-1 axes on inputs of one
                // rank (MergeBroadcastShape), the masks need equal shapes,
                // TensorDot gives one value.
                std::vector<std::vector<size_t>> inputs;
                inputs.reserve(node->inputs.size());
                // Input 3+ can have several links. Match the runtime's stable
                // pin order instead of sizing the model from just its first link.
                for (const auto& pin : node->inputs) {
                    for (const auto& link : links) {
                        if (link.to_node != node->id || link.to_pin != pin.id) continue;
                        const auto fed = pin_shapes.find(link.from_pin);
                        if (fed != pin_shapes.end()) inputs.push_back(fed->second);
                        if (!pin.is_variadic) break;
                    }
                }
                std::vector<size_t> merged = inputs.empty() ? current_shape : inputs.front();
                std::string mismatch;
                // Before the data is loaded a branch's shape may be unknown
                // (a paired speech set's audio frames come from its loaded
                // recordings): the merge's shape is unknown too, not a
                // mismatch; the Data Input's not-loaded error says what to
                // do (TOFIX251 251.13b).
                const bool waits_for_data =
                    !data_loaded && std::any_of(inputs.begin(), inputs.end(),
                                                [](const std::vector<size_t>& shape) { return shape.empty(); });
                if (waits_for_data) {
                    merged.clear();
                } else if (node->type == gui::NodeType::TensorDot) {
                    merged = {1};
                } else if (node->type == gui::NodeType::TensorBatchMatMul) {
                    // Per sample [n, k] x [k, m] -> [n, m] (Input 1 times Input 2).
                    if (inputs.size() != 2 || inputs[0].size() != 2 || inputs[1].size() != 2) {
                        mismatch = "Tensor Batch MatMul needs two [rows, columns] matrices per sample";
                    } else if (inputs[0][1] != inputs[1][0]) {
                        mismatch = "Tensor Batch MatMul inner sizes differ: [" + ShapeListText(inputs[0]) +
                                   "] x [" + ShapeListText(inputs[1]) + "] (A's columns must equal B's rows)";
                    } else {
                        merged = {inputs[0][0], inputs[1][1]};
                    }
                } else if (node->type == gui::NodeType::Concatenate && !inputs.empty()) {
                    int dim;
                    try {
                        dim = spatial::ParseIntParam(node->parameters, "dim", 1);
                    } catch (const std::invalid_argument& error) {
                        AddIssue(config, IssueLevel::Error, std::string("Concatenate ") + error.what(),
                                 node->id, node->name, errors::Compiler::InvalidParameter);
                        continue;
                    }
                    const auto axis = sample_axis(dim, merged.size());
                    if (!axis) {
                        mismatch = "Concatenate dim " + std::to_string(dim) +
                                   " is outside the input [" + ShapeListText(merged) + "]";
                    } else {
                        for (size_t i = 1; i < inputs.size() && mismatch.empty(); ++i) {
                            const auto& other = inputs[i];
                            if (other.size() != merged.size()) {
                                mismatch = "Concatenate inputs have different ranks";
                                break;
                            }
                            for (size_t d = 0; d < merged.size(); ++d) {
                                if (d == *axis || other[d] == merged[d]) continue;
                                mismatch = "Concatenate inputs differ outside dim " + std::to_string(dim) +
                                           ": [" + ShapeListText(merged) + "] and [" + ShapeListText(other) + "]";
                                break;
                            }
                            if (!mismatch.empty()) break;
                            const size_t width = other[*axis];
                            if (width > (std::numeric_limits<size_t>::max)() - merged[*axis]) {
                                mismatch = "Concatenate dimension overflow at dim " + std::to_string(dim);
                                merged.clear();
                                break;
                            }
                            // 0: a number of steps that is not known
                            merged[*axis] = merged[*axis] && width ? merged[*axis] + width : 0;
                        }
                        // Backward splits the gradient with Tensor::Split's int indices.
                        if (mismatch.empty() && purpose == Purpose::Training &&
                            merged[*axis] > static_cast<size_t>((std::numeric_limits<int>::max)())) {
                            mismatch = "Concatenate dimension exceeds the native gradient indexing range";
                            merged.clear();
                        }
                    }
                } else {
                    const bool broadcasts = IsBroadcastingMerge(node->type);
                    for (size_t i = 1; i < inputs.size(); ++i) {
                        const auto next = broadcasts ? MergeBroadcastShape(merged, inputs[i])
                                                     : (inputs[i] == merged ? std::optional(merged) : std::nullopt);
                        if (!next) {
                            mismatch = node->name + " needs inputs of one shape: [" +
                                       ShapeListText(merged) + "] and [" +
                                       ShapeListText(inputs[i]) + "]" +
                                       (broadcasts ? " (inputs of one rank may differ where one of them is 1, as "
                                                     "in PyTorch; Unsqueeze adds a size-1 axis)"
                                                   : "");
                            break;
                        }
                        merged = *next;
                    }
                }
                if (mismatch.empty()) {
                    size_t count = 1;
                    for (size_t dim : merged) {
                        if (!CheckedMultiplySize(count, dim, count)) {
                            mismatch = node->name + " merged sample element count overflow";
                            merged.clear();
                            break;
                        }
                    }
                }
                if (!mismatch.empty()) {
                    // Two paths of one sequence that keep different steps: say
                    // which layers, not only the shapes.
                    for (const SequenceMergeDifference& difference : ResolveSequencePaths(config).differences)
                        if (difference.merge_node == node->id) {
                            mismatch = SequenceMergeRefusal(config, difference);
                            break;
                        }
                    AddIssue(config, IssueLevel::Error, mismatch, node->id, node->name,
                             errors::Compiler::TensorShapeMismatch);
                }
                record_outputs(*node, merged);
                config.graph_op_output_shapes[node->id] = {merged};
            }
            continue;
        }

        if (sequence_fusion &&
            (node->id == sequence_fusion->word_node_id ||
             node->id == sequence_fusion->pos_node_id)) {
            if (sequence_fusion_emitted) continue;
            sequence_fusion_emitted = true;
            const gui::MLNode* word = FindNodeById(sequence_fusion->word_node_id, nodes);
            const gui::MLNode* pos = FindNodeById(sequence_fusion->pos_node_id, nodes);
            const gui::MLNode* concat = FindNodeById(sequence_fusion->concat_node_id, nodes);
            if (!config.layers.empty()) {
                AddIssue(config, IssueLevel::Error,
                         "Word + POS fusion must be the first model layer: the "
                         "Embeddings read token ids straight from the DataLoader.",
                         concat->id, concat->name,
                         errors::Compiler::UnsupportedTrainingNode);
            }
            CompiledLayer layer = MakeSequenceFeatureFusionLayer(*word, *pos, *concat);
            layer.input_shape = current_shape;
            const size_t width =
                ParseSizeParam(layer.parameters, "word_embedding_dim", 256) +
                ParseSizeParam(layer.parameters, "pos_embedding_dim", 32);
            layer.output_shape = current_shape.empty()
                ? std::vector<size_t>{width}
                : std::vector<size_t>{current_shape[0], width};
            current_shape = layer.output_shape;
            config.layers.push_back(layer);
            continue;
        }

        // Extension nodes (TOFIX125): their own shape function and module.
        // An extension loss is the objective, not a layer (P7).
        if (node->type == gui::NodeType::PluginCustom) {
            if (!ContainsWhenFiltered(training_path_ids, node->id) || IsExtensionLossNode(*node)) {
                continue;
            }
            CompiledLayer layer;
            if (CompileExtensionLayer(*node, current_shape, config, layer)) {
                current_shape = layer.output_shape;
                // A trainable extension layer can be the final class/logit
                // projection, as a built-in Dense is (TOFIX125); activations
                // keep the size of the layer before them.
                if (IsTrainableExtensionLayer(*node) && !layer.output_shape.empty()) {
                    config.output_size = layer.output_shape.back();
                }
                config.layers.push_back(std::move(layer));
            }
            continue;
        }

        // Handle model layers and activations
        if (IsModelLayer(node->type) || IsActivation(node->type)) {
            if (const auto reason =
                    ResolveInvalidDenseActivationConfigurationReason(
                        node->type, node->parameters)) {
                AddIssue(config, IssueLevel::Error, *reason, node->id,
                         node->name, errors::Compiler::InvalidParameter);
            }
            if (const auto reason =
                    ResolveInvalidSequenceProjectionConfigurationReason(
                        node->type, node->parameters)) {
                AddIssue(config, IssueLevel::Error, *reason, node->id,
                         node->name, errors::Compiler::InvalidParameter);
            }
            if (const auto reason =
                    ResolveInvalidNormalizationRegularizationConfigurationReason(
                        node->type, node->parameters)) {
                AddIssue(config, IssueLevel::Error, *reason, node->id,
                         node->name, errors::Compiler::InvalidParameter);
            }
            if (const auto reason = ResolveInvalidTransformerConfigurationReason(
                    node->type, node->parameters)) {
                AddIssue(config, IssueLevel::Error, *reason, node->id,
                         node->name, errors::Compiler::InvalidParameter);
            }
            const bool recurrent = node->type == gui::NodeType::LSTM || node->type == gui::NodeType::GRU ||
                                   node->type == gui::NodeType::RNN;
            // The data's rows, [C*L] channel after channel, reach a recurrent
            // layer (a Time Series Window's), a Conv1D or a 1-D pool as steps.
            // In a chain the model builder adds the layout modules; a graph
            // that branches turns them on the edge.
            if (recurrent || spatial::IsSequenceWindowLayer(node->type)) {
                const std::vector<size_t> steps =
                    recurrent ? config.sequence_input_shape : SequenceInputSample(config);
                if (branched) {
                    if (ReadDataRowsAsSteps(config, node->id, steps)) current_shape = steps;
                } else if (config.layers.empty() && (recurrent ? steps.size() == 2
                                                               : current_shape.size() < 3 && !InputIsSequenceSteps(config))) {
                    current_shape = steps;
                }
            }
            CompiledLayer layer = ExtractLayerConfig(*node);
            layer.input_shape = current_shape;
            if (node->type == gui::NodeType::LengthRegulator) {
                layer.output_shape = CompileLengthRegulator(*node, nodes, links, pin_shapes, config, layer);
            } else if (node->type == gui::NodeType::MonotonicAlignment) {
                layer.output_shape = CompileMonotonicAlignment(*node, nodes, links, pin_shapes, config, layer);
            } else if (node->type == gui::NodeType::DurationAverage) {
                layer.output_shape = CompileDurationAverage(*node, nodes, links, pin_shapes, config);
            } else if (node->type == gui::NodeType::ApplyMask) {
                layer.output_shape = CompileApplyMask(*node, nodes, links, pin_shapes, config, layer);
            } else if (node->type == gui::NodeType::PairedEmbeddings) {
                layer.output_shape = CompilePairedEmbeddings(*node, links, pin_shapes, config);
            } else if (node->type == gui::NodeType::LinearAttention) {
                // [length, embed_dim] in and out (TOFIX140 Group C).
                const auto feature_map = node->parameters.find("feature_map");
                if (feature_map != node->parameters.end() && feature_map->second != "elu" &&
                    feature_map->second != "relu") {
                    AddIssue(config, IssueLevel::Error,
                             "Linear Attention feature_map must be elu or relu, got '" + feature_map->second + "'",
                             node->id, node->name, errors::Compiler::InvalidParameter);
                }
                try {
                    const auto settings = ReadAttentionNodeConfiguration(node->type, node->parameters);
                    if (current_shape.size() != 2 || current_shape.back() != static_cast<size_t>(settings.width)) {
                        AddIssue(config, IssueLevel::Error,
                                 "Linear Attention needs a [length, " + std::to_string(settings.width) +
                                     "] sequence (embed_dim), got [" + ShapeListText(current_shape) + "]",
                                 node->id, node->name, errors::Compiler::TensorShapeMismatch);
                    }
                } catch (const std::invalid_argument& e) {
                    AddIssue(config, IssueLevel::Error, e.what(), node->id, node->name, errors::Compiler::InvalidParameter);
                }
            }
            if (layer.input_shape.size() == 2 && layer.input_shape.front() && layer.input_shape.back() &&
                (node->type == gui::NodeType::TransformerEncoder || gui::IsDecoderBlockNode(node->type) ||
                 node->type == gui::NodeType::MultiHeadAttention || node->type == gui::NodeType::LinearAttention ||
                 node->type == gui::NodeType::CrossAttention)) {
                try {
                    attention_dimensions::Elements({layer.input_shape.front(), layer.input_shape.back()},
                                                   "Attention sample");
                } catch (const std::invalid_argument& e) {
                    AddIssue(config, IssueLevel::Error, e.what(), node->id, node->name,
                             errors::Compiler::TensorShapeMismatch);
                }
            }
            if (node->type == gui::NodeType::PReLU) {
                const auto prelu = ReadPReLUConfiguration(layer.parameters);
                if (!prelu.error.empty()) {
                    AddIssue(config, IssueLevel::Error, prelu.error, node->id, node->name,
                             errors::Compiler::InvalidParameter);
                } else if (prelu.slopes > 1 && layer.input_shape.size() == 1 && layer.input_shape[0] &&
                           static_cast<size_t>(prelu.slopes) != layer.input_shape[0]) {
                    AddIssue(config, IssueLevel::Error, "PReLU needs one slope or one per input feature",
                             node->id, node->name, errors::Compiler::TensorShapeMismatch);
                }
            }
            // A transformer layer takes its width from its parameter (default
            // 512); the model builder refuses a sequence of another width, so
            // say it here, before Train.
            if (TransformerConfiguration transformer; layer.input_shape.size() >= 2 &&
                layer.input_shape.back() > 0 &&
                !ResolveTransformerConfiguration(node->type, layer.parameters, transformer) &&
                (node->type == gui::NodeType::MultiHeadAttention ||
                 node->type == gui::NodeType::TransformerEncoder ||
                 gui::IsDecoderBlockNode(node->type) ||
                 node->type == gui::NodeType::PositionalEncoding) &&
                transformer.model_width != layer.input_shape.back()) {
                const char* width_name =
                    node->type == gui::NodeType::MultiHeadAttention ? "embed_dim" : "d_model";
                AddIssue(config, IssueLevel::Error,
                         node->name + " needs a sequence " + std::to_string(transformer.model_width) +
                             " wide (" + width_name + "), got [" + ShapeListText(layer.input_shape) +
                             "]: set " + width_name + " to " + std::to_string(layer.input_shape.back()) +
                             ", or make the layer before it that wide",
                         node->id, node->name, errors::Compiler::TensorShapeMismatch);
            }

            if (const auto dimensions = InvalidRecurrentDimensions(node->type, layer.parameters)) {
                AddIssue(config, IssueLevel::Error, *dimensions, node->id, node->name,
                         errors::Compiler::InvalidParameter);
            } else if (const auto reason =
                    ResolvePipelineUnsupportedSequentialModelConfigurationReason(
                        node->type, layer.parameters)) {
                AddIssue(config, IssueLevel::Error, *reason, node->id,
                         node->name,
                         errors::Compiler::UnsupportedTrainingNode);
            } else if (const auto warning = RecurrentDropoutWarning(node->type, layer.parameters)) {
                AddIssue(config, IssueLevel::Warning, *warning, node->id, node->name);
            }
            if (recurrent &&
                HasConnectedSelectedOutputPinNamed(
                    *node, links, training_path_ids, "Hidden")) {
                AddIssue(
                    config,
                    IssueLevel::Error,
                    "The legacy Hidden output pin is not routed by the Engine "
                    "sequential model. Leave Hidden disconnected and use Output.",
                    node->id,
                    node->name,
                    errors::Compiler::UnsupportedTrainingNode);
            }

            // Infer output shape
            if (node->type == gui::NodeType::LengthRegulator || node->type == gui::NodeType::MonotonicAlignment ||
                node->type == gui::NodeType::DurationAverage || node->type == gui::NodeType::ApplyMask ||
                node->type == gui::NodeType::PairedEmbeddings) {
                // Set above (CompileLengthRegulator: [frames, D], not its
                // Encodings' [characters, D]; CompileMonotonicAlignment:
                // [characters], not its Means' [characters, F];
                // CompileDurationAverage: [characters, 1], not its Values'
                // [frames, 1]; CompileApplyMask: [samples, 1], not its Mask's
                // [frames, bins]; CompilePairedEmbeddings: [2, numbers], not
                // its A's [numbers]).
            } else if (spatial::IsSequenceWindowLayer(node->type)) {
                // [steps, features]: any layer that gives steps, or the data's rows.
                layer.output_shape.clear();
                try {
                    if (current_shape.size() == 2) {
                        layer.output_shape = spatial::SequenceSampleShapeAfter(node->type, layer.parameters,
                                                                               current_shape);
                    } else if (current_shape.empty()) {
                        spatial::ResolveGeometry(node->type, layer.parameters, 0);
                    } else {
                        const bool conv = node->type == gui::NodeType::Conv1D;
                        const std::string got = "[" + ShapeListText(current_shape) + "]";
                        const std::string flat = conv ? "Conv" : node->type == gui::NodeType::MaxPool1D ? "Max Pool "
                                                                                                          : "Avg Pool ";
                        AddIssue(config, IssueLevel::Error,
                                 current_shape.size() == 1
                                     ? "'" + node->name + "' needs a sequence [steps, features] and gets " + got +
                                           ": put it before the layer that ended the sequence, or on the data"
                                 : current_shape.size() == 3
                                     ? "'" + node->name + "' reads sequences and gets an image " + got + ": use " +
                                           flat + "2D"
                                     : "'" + node->name + "' reads sequences and gets a volume " + got +
                                           (conv ? ": use Conv3D" : ""),
                                 node->id, node->name, errors::Compiler::TensorShapeMismatch);
                    }
                } catch (const std::invalid_argument& error) {
                    AddIssue(config, IssueLevel::Error, error.what(), node->id, node->name,
                             errors::Compiler::TensorShapeMismatch);
                }
            } else if (node->type == gui::NodeType::Conv3D) {
                // [D, H, W, C] volume rows (TOFIX140 Group C): the Data Input's
                // shape, or a Conv3D output (spatial_layer_shapes.h).
                layer.output_shape.clear();
                if (current_shape.size() != 4) {
                    AddIssue(config, IssueLevel::Error,
                             node->name + " needs a [D, H, W, C] volume and gets " +
                                 (current_shape.empty() ? std::string("no shape yet")
                                                        : "[" + ShapeListText(current_shape) + "]") +
                                 ": set the Data Input's shape to [D, H, W, C] and make Conv3D the first "
                                 "model layer, or put it after another Conv3D",
                             node->id, node->name, errors::Compiler::TensorShapeMismatch);
                } else {
                    try {
                        layer.output_shape = spatial::Conv3DSampleShapeAfter(layer.parameters, current_shape);
                    } catch (const std::invalid_argument& error) {
                        AddIssue(config, IssueLevel::Error, error.what(), node->id, node->name,
                                 errors::Compiler::TensorShapeMismatch);
                    }
                }
            } else if (node->type == gui::NodeType::AttentivePool) {
                layer.output_shape = CompileAttentivePool(*node, current_shape, config);
            } else if (node->type == gui::NodeType::CosineDense) {
                layer.output_shape = CompileCosineDense(*node, current_shape, nodes, links, dataset_node, config, layer);
            } else if (spatial::IsSpatialLayer(node->type, current_shape)) {
                // The one spatial rule (spatial_layer_shapes.h): the same
                // formulas feed the model builder and the training ingress.
                layer.output_shape = current_shape;
                if (node->type == gui::NodeType::Upsample ||
                    node->type == gui::NodeType::PixelShuffle) {
                    UpsamplingConfiguration resolved;
                    if (const auto reason = ResolveUpsamplingConfiguration(
                            node->type, layer.parameters, resolved)) {
                        AddIssue(config, IssueLevel::Error, *reason, node->id,
                                 node->name, errors::Compiler::InvalidParameter);
                    } else {
                        layer.scale_factor = resolved.factor;
                        layer.upsample_mode = resolved.mode;
                    }
                }
                if (current_shape.size() != 3) {
                    AddIssue(config, IssueLevel::Error,
                             node->name + " needs an image-shaped input [H, W, C]" +
                                 (node->type == gui::NodeType::SqueezeExcitation ? " or a sequence [steps, channels]" : "") +
                                 "; it has " +
                                 (current_shape.empty() ? std::string("no shape yet")
                                                        : "[" + ShapeListText(current_shape) + "]"),
                             node->id, node->name, errors::Compiler::TensorShapeMismatch);
                } else {
                    try {
                        layer.output_shape = spatial::SampleShapeAfter(
                            node->type, layer.parameters, current_shape);
                    } catch (const std::logic_error& error) {
                        AddIssue(config, IssueLevel::Error, error.what(), node->id,
                                 node->name, errors::Compiler::TensorShapeMismatch);
                    } catch (const std::overflow_error& error) {
                        AddIssue(config, IssueLevel::Error, error.what(), node->id,
                                 node->name, errors::Compiler::TensorShapeMismatch);
                    }
                }
            } else if (node->type == gui::NodeType::Reshape ||
                node->type == gui::NodeType::View ||
                node->type == gui::NodeType::Squeeze ||
                node->type == gui::NodeType::Unsqueeze ||
                node->type == gui::NodeType::Permute ||
                node->type == gui::NodeType::TensorBroadcastTo ||
                node->type == gui::NodeType::TensorExpand ||
                node->type == gui::NodeType::TensorIndexSelect) {
                std::string error;
                bool ok = false;
                if (node->type == gui::NodeType::Permute) {
                    ok = ResolvePermuteTargetShape(layer.parameters,
                                                   current_shape,
                                                   layer.output_shape,
                                                   layer.dims,
                                                   error);
                } else {
                    ok = ResolveShapeOpTargetShape(node->type,
                                                   layer.parameters,
                                                   current_shape,
                                                   layer.output_shape,
                                                   error);
                }
                if (!ok) {
                    AddIssue(config, IssueLevel::Error, error, node->id,
                             node->name, errors::Compiler::TensorShapeMismatch);
                    layer.output_shape = current_shape;
                }
            } else if (node->type == gui::NodeType::TensorPow ||
                       node->type == gui::NodeType::TensorClip) {
                std::string error;
                if (!ValidateTensorScalarMathParams(node->type,
                                                    layer.parameters,
                                                    error)) {
                    AddIssue(config, IssueLevel::Error, error, node->id,
                             node->name, errors::Compiler::InvalidParameter);
                }
                layer.output_shape = current_shape;
            } else if (node->type == gui::NodeType::TensorCompare ||
                       node->type == gui::NodeType::TensorLogicalMask) {
                std::string error;
                if (HasConnectedInputAfterFirst(*node, links)) {
                    error = node->type == gui::NodeType::TensorCompare
                        ? "TensorCompare currently supports only scalar comparison; disconnect input B"
                        : "TensorLogicalMask currently supports only unary op=not; disconnect input B";
                    AddIssue(config, IssueLevel::Error, error, node->id,
                             node->name, errors::Compiler::InvalidParameter);
                } else if (!ValidateTensorMaskParams(node->type,
                                                     layer.parameters,
                                                     error)) {
                    AddIssue(config, IssueLevel::Error, error, node->id,
                             node->name, errors::Compiler::InvalidParameter);
                }
                layer.output_shape = current_shape;
            } else if (node->type == gui::NodeType::TensorSum ||
                       node->type == gui::NodeType::TensorMean ||
                       node->type == gui::NodeType::TensorMax ||
                       node->type == gui::NodeType::TensorMin ||
                       node->type == gui::NodeType::TensorProd ||
                       node->type == gui::NodeType::TensorVar ||
                       node->type == gui::NodeType::TensorStd) {
                std::string error;
                if (!ResolveReductionTargetShape(node->type,
                                                 layer.parameters,
                                                 current_shape,
                                                 layer.output_shape,
                                                 error)) {
                    AddIssue(config, IssueLevel::Error, error, node->id,
                             node->name, errors::Compiler::TensorShapeMismatch);
                    layer.output_shape = current_shape;
                }
            } else if (node->type == gui::NodeType::TimeDistributed) {
                if (current_shape.size() < 2) {
                    AddIssue(config,
                             IssueLevel::Error,
                             "TimeDistributed requires sequence input shape [seq_len, features]",
                             node->id,
                             node->name,
                             errors::Compiler::TensorShapeMismatch);
                    layer.output_shape = current_shape;
                } else {
                    layer.output_shape = InferOutputShape(layer, current_shape);
                }
            } else {
                try {
                    layer.output_shape = InferOutputShape(layer, current_shape);
                } catch (const std::overflow_error& error) {
                    AddIssue(config, IssueLevel::Error, layer.name + " " + error.what(),
                             node->id, node->name, errors::Compiler::TensorShapeMismatch);
                    return config;
                }
            }
            current_shape = layer.output_shape;
            if (branched) record_outputs(*node, current_shape);

            config.layers.push_back(layer);

            // Track output size from final class/logit projection layers.
            if (node->type == gui::NodeType::Dense || node->type == gui::NodeType::CosineDense ||
                node->type == gui::NodeType::TimeDistributed) {
                config.output_size = layer.units;
            }
        }
    }

    const SequencePaths sequence_paths = ResolveSequencePaths(config);
    // A target with one entry a step (a padded part, or a label per token)
    // needs a prediction with its steps, not a Conv1D's or a pool's fewer.
    const auto refuse_changed_steps = [&](const CompiledLoss& compiled_loss, const std::string& head,
                                          const SequencePath& path, const gui::MLNode* loss) {
        const bool target_steps = (compiled_loss.target_padded && LossReadsTargetLengths(compiled_loss.type)) ||
                                  config.sequence_batch.enabled;
        if (!target_steps || !path.origin || path.rule.KeepsEveryLength()) return false;
        const CompiledFieldPin* target_field = config.FieldNamed(compiled_loss.target_part);
        const std::string unit = config.sequence_batch.enabled                          ? "token"
                                 : target_field && target_field == config.SoundField()  ? "frame"
                                 : target_field && config.loader_pins.OfTable()         ? "step"
                                 : compiled_loss.target_part == kCleanPart              ? "sample"
                                                                                        : "character";
        AddIssue(config, IssueLevel::Error,
                 "'" + head + "' needs one prediction per " + unit + ", but " + StepsChangedText(config, path),
                 loss ? loss->id : -1, loss ? loss->name : std::string(), errors::Compiler::LabelOutputShapeMismatch);
        return true;
    };
    // In a branched graph the model output is whatever feeds the loss (the
    // first loss's); each loss's own prediction width is its (TOFIX251 251.15).
    for (size_t i = 0; i < config.losses.size(); ++i) {
        CompiledLoss& compiled_loss = config.losses[i];
        if (!branched || i >= config.graph_plan.heads.size()) {
            if (i == 0) compiled_loss.output_size = config.output_size;
            if (!branched && !config.layers.empty()) {
                const auto path = sequence_paths.outputs.find(config.layers.back().node_id);
                if (path != sequence_paths.outputs.end())
                    refuse_changed_steps(compiled_loss, config.layers.back().name, path->second, loss_node);
            }
            continue;
        }
        const CompiledLossHead& head = config.graph_plan.heads[i];
        const std::vector<size_t>* predicted = nullptr;
        const std::vector<size_t>* wanted = nullptr;
        const gui::MLNode* head_node = nullptr;
        const SequencePath* head_path = nullptr;
        for (const auto& edge : config.graph_plan.edges) {
            if (edge.to_node_id != head.loss_node_id) continue;
            const auto found = pin_shapes.find(edge.from_pin_id);
            if (found == pin_shapes.end()) continue;
            if (edge.to_pin_id == head.prediction_pin_id) {
                predicted = &found->second;
                head_node = FindNodeById(edge.from_node_id, nodes);
                const auto path = sequence_paths.outputs.find(edge.from_node_id);
                if (path != sequence_paths.outputs.end()) head_path = &path->second;
            } else if (edge.to_pin_id == head.label_target_pin_id) {
                wanted = &found->second;
            }
        }
        // Two rows a sample for a Matching Pairs Loss: no width of classes or
        // values another loss could check (CheckMatchingPairs refuses it).
        if (head_node && head_node->type == gui::NodeType::PairedEmbeddings &&
            !LossComparesPairs(compiled_loss.type)) {
            if (i == 0) config.output_size = 0;
            continue;
        }
        if (predicted && !predicted->empty()) {
            compiled_loss.output_size = predicted->back();
            if (i == 0) config.output_size = compiled_loss.output_size;
        } else if (i == 0) {
            compiled_loss.output_size = config.output_size;
        }
        if (head_node && head_path &&
            refuse_changed_steps(compiled_loss, head_node->name, *head_path, FindNodeById(head.loss_node_id, nodes)))
            continue;
        // A padded target into a loss that reads each row's length (TOFIX251
        // 251.14): the prediction gives the target's values a step.
        if (compiled_loss.target_padded && LossReadsTargetLengths(compiled_loss.type) && predicted && wanted &&
            head_node) {
            const gui::MLNode* loss = FindNodeById(head.loss_node_id, nodes);
            std::string refusal =
                PaddedTargetShapeRefusal(head_node->name, *predicted, compiled_loss.TargetPart(), *wanted);
            if (loss && !refusal.empty() && compiled_loss.target_part == kCleanPart)
                refusal = "'" + loss->name + "' compares the prediction with the clean clip sample by sample, and '" +
                          head_node->name + "' gives [" + ShapeListText(*predicted) +
                          "] a clip: turn it into sound with an Apply Mask and wire that node's output to Prediction";
            if (loss && !refusal.empty())
                AddIssue(config, IssueLevel::Error, std::move(refusal), loss->id, loss->name,
                         errors::Compiler::LabelOutputShapeMismatch);
        }
    }

    CompileAnswers(nodes, config);

    if (config.is_time_series && config.output_size > 0 && config.target.origin != TargetOrigin::Input &&
        config.output_size != config.time_series_target_width) {
        AddIssue(
            config,
            IssueLevel::Error,
            "TimeSeriesWindow target width (" +
                std::to_string(config.time_series_target_width) +
                ") does not match the model output width (" +
                std::to_string(config.output_size) +
                "). Set the final projection to the forecast horizon.",
            -1,
            "",
            errors::Compiler::LabelOutputShapeMismatch);
    }

    // Extract loss configuration
    if (loss_node) {
        config.loss_type = loss_node->type;
        config.loss_params = loss_node->parameters;
        const auto descriptor = IsExtensionLossNode(*loss_node)
            ? ExtensionNodeRegistry::Instance().Find(loss_node->extension_type_id)
            : std::nullopt;
        // Not installed: ValidateExtensionNodes refused the graph.
        if (descriptor) {
            config.loss_extension_type_id = loss_node->extension_type_id;
            config.loss_extension_version = descriptor->version;
            config.loss_extension_name = descriptor->metadata.name;
            // The extension says what its targets are.
            if (config.target.value_kind == TargetValueKind::Unspecified) {
                config.target.value_kind = descriptor->loss_target == ExtensionLossTarget::Continuous
                    ? TargetValueKind::Continuous
                    : TargetValueKind::Categorical;
            }
        }

        // Resolve target semantics once, at compile time. Target-producing
        // graph operators may already be more specific; otherwise the
        // objective supplies the narrow default used by runtime metrics.
        if (config.target.value_kind == TargetValueKind::Unspecified) {
            switch (config.loss_type) {
                case gui::NodeType::MSELoss:
                case gui::NodeType::L1Loss:
                case gui::NodeType::SmoothL1Loss:
                case gui::NodeType::HuberLoss:
                    config.target.value_kind = TargetValueKind::Continuous;
                    break;
                case gui::NodeType::CoxLoss:
                    config.target.value_kind = TargetValueKind::TimeToEvent;
                    break;
                case gui::NodeType::MatchingPairsLoss:
                    config.target.value_kind = TargetValueKind::Pairs;
                    break;
                default:
                    config.target.value_kind = TargetValueKind::Categorical;
                    break;
            }
        }
    }
    // Every loss (TOFIX251 251.15): the first one's targets are read as the
    // run's target contract says; each loss's parameters on its own node; the
    // labels; what several losses cannot train.
    if (!config.losses.empty()) config.losses.front().continuous = UsesContinuousTargetMetrics(config);
    for (size_t i = 0; i < config.losses.size() && i < loss_nodes.size(); ++i)
        ValidateLossParameters(*loss_nodes[i], config.losses[i], config);
    CompileAngularMarginLosses(nodes, links, loss_nodes, config);
    CheckMatchingPairs(nodes, links, dataset_node, purpose, config);
    LabelLosses(loss_nodes, config);
    WarnWhereInputPasses(own_input.pin, config);
    ValidateSeveralLosses(nodes, links, loss_nodes, optimizer_node, UsesContinuousTargetMetrics(config), config);
    ValidateLossesOnDataInput(nodes, links, dataset_node, loss_nodes, optimizer_node, config);
    ValidateOneOptimizer(nodes, links, loss_nodes, optimizer_node, config);
    // The class settings of a loss after the first, on its own node (the
    // first's are checked below with the run's classes).
    for (size_t i = 1; i < loss_nodes.size(); ++i) {
        if (loss_nodes[i]->type == gui::NodeType::CrossEntropyLoss) {
            ValidateCrossEntropyWeightParams(config, *loss_nodes[i]);
            ValidateLabelSmoothing(config, *loss_nodes[i]);
        } else if (loss_nodes[i]->type == gui::NodeType::BCEWithLogits) {
            ValidateBCEWithLogitsPosWeight(config, *loss_nodes[i]);
            ValidateLabelSmoothing(config, *loss_nodes[i]);
        }
    }

    ResolveTimeToEventTarget(dataset_node, loss_node, loss_nodes, config);
    ExtractRegressionTargetTransform(nodes, links, training_path_ids, config);

    // Extract optimizer configuration
    if (optimizer_node) {
        ExtractOptimizerConfiguration(*optimizer_node, config);
    }
    ExtractSchedulerConfiguration(nodes, links, optimizer_node, config);
    ExtractRegularizationConfiguration(nodes, links, loss_node, optimizer_node, config);
    ExtractMetricSamplingConfiguration(nodes, training_path_ids, loss_node, config);
    // What leaves a layer of the model, or a merge on its path, per row.
    const auto shape_after = [&](int node_id) -> const std::vector<size_t>* {
        for (const auto& layer : config.layers)
            if (layer.node_id == node_id) return &layer.output_shape;
        const auto& ops = config.graph_op_node_ids;
        const gui::MLNode* node = FindNodeById(node_id, nodes);
        // A Split gives several outputs, and the forward stops after one.
        if (!branched || !node || node->outputs.empty() || node->type == gui::NodeType::Split || std::find(ops.begin(), ops.end(), node_id) == ops.end())
            return nullptr;
        const auto found = pin_shapes.find(node->outputs.front().id);
        return found == pin_shapes.end() ? nullptr : &found->second;
    };
    ExtractMetricEvaluationConfiguration(nodes, links, loss_node, shape_after, config);

    // The class-index losses (Cross Entropy, Focal, NLL, Preference): at
    // least two outputs, and the Output node's class count is the output width.
    if (UsesClassIndexTargets(config.loss_type)) {
        if (config.loss_type == gui::NodeType::CrossEntropyLoss) {
            config.preprocessing.has_onehot = true;
        }

        // Try to get num_classes from Output node's class-count parameters.
        const gui::MLNode* output_node = FindFirstReachableNodeOfType(
            nodes, training_path_ids, gui::NodeType::Output);
        if (!output_node) {
            output_node = FindFirstReachableNodeOfType(
                nodes, training_path_ids, gui::NodeType::SequenceTagOutput);
        }
        if (!output_node) {
            output_node = FindOutputNode(nodes);
        }
        if (output_node) {
            auto it = output_node->parameters.find(
                output_node->type == gui::NodeType::SequenceTagOutput
                    ? "num_tags"
                    : "num_classes");
            if (it != output_node->parameters.end() && !it->second.empty()) {
                try {
                    config.preprocessing.num_classes = std::stoul(it->second);
                    CYXWIZ_BUILDER_INFO("GraphCompiler: num_classes={} from output node",
                                 config.preprocessing.num_classes);
                } catch (...) {
                    config.preprocessing.num_classes = 0;  // Will fall back below
                }
            }
        }

        // Fallback to output_size if Output node doesn't specify classes. A
        // graph with no Output node (a data-only graph) has nothing to warn
        // about; its missing model is reported as a compile issue.
        if (config.preprocessing.num_classes == 0) {
            config.preprocessing.num_classes = config.output_size;
            if (output_node) {
                spdlog::warn("GraphCompiler: num_classes not specified in Output node, using output_size={}",
                             config.output_size);
            }
        }

        if (config.output_size > 0 && config.output_size < 2) {
            AddIssue(config, IssueLevel::Error,
                     config.GetLossName() +
                     " requires at least two prediction logits; "
                     "the selected model path outputs " +
                     std::to_string(config.output_size),
                     -1,
                     "",
                     errors::Compiler::LabelOutputShapeMismatch);
        }

        if (config.preprocessing.num_classes > 0 &&
            config.output_size > 0 &&
            config.preprocessing.num_classes != config.output_size) {
            AddIssue(config, IssueLevel::Error,
                     config.GetLossName() + " class count (" +
                     std::to_string(config.preprocessing.num_classes) +
                     ") does not match the model output size (" +
                     std::to_string(config.output_size) + ")",
                     -1,
                     "",
                     errors::Compiler::LabelOutputShapeMismatch);
        }

        if (loss_node && loss_node->type == gui::NodeType::CrossEntropyLoss) {
            ValidateCrossEntropyWeightParams(config, *loss_node);
            ValidateLabelSmoothing(config, *loss_node);
        }
    }

    if (config.loss_type == gui::NodeType::BCELoss ||
        config.loss_type == gui::NodeType::BCEWithLogits) {
        if (config.output_size > 0 && config.output_size != 1 && !UsesContinuousTargetMetrics(config)) {
            const char* loss_name = config.loss_type == gui::NodeType::BCELoss
                ? "BCELoss"
                : "BCEWithLogits";
            AddIssue(config, IssueLevel::Error,
                     std::string(loss_name) +
                     " requires a single prediction output for binary "
                     "classification; the selected model path outputs " +
                     std::to_string(config.output_size),
                     -1,
                     "",
                     errors::Compiler::LabelOutputShapeMismatch);
        }
        if (loss_node && loss_node->type == gui::NodeType::BCEWithLogits) {
            ValidateBCEWithLogitsPosWeight(config, *loss_node);
            ValidateLabelSmoothing(config, *loss_node);
        }
    }

    // What each loss takes against what the last op before it gives
    // (loss_prediction_form.h). With several losses a last op a loss applies
    // itself stays in the model, so it is refused (TOFIX251 251.15); a graph
    // refused for its several losses is not told of it.
    const bool several = loss_nodes.size() > 1 && !LossThatComparesPairs(loss_nodes);
    for (size_t i = 0; i < loss_nodes.size(); ++i) {
        const gui::MLNode& head_loss = *loss_nodes[i];
        const LastPredictionOp last_op = i == 0 ? last_prediction_op
                                         : i < config.graph_plan.heads.size()
                                             ? FindLastPredictionOp(config.graph_plan, config.graph_plan.heads[i])
                                             : LastPredictionOp{};
        const size_t width = i == 0 ? config.output_size : config.losses.at(i).output_size;
        const LossFormCheck form = CheckLossPredictionForm(head_loss.type, last_op, width);
        if (form.verdict == LossFormVerdict::LeftOut && several) {
            AddIssue(config, IssueLevel::Error,
                     "'" + head_loss.name + "' applies '" + last_op.node_name +
                         "' itself, and a graph with several losses leaves no layer out of its model: remove '" +
                         last_op.node_name + "'",
                     last_op.node_id, last_op.node_name, errors::Compiler::LossPredictionForm);
        } else if (form.verdict == LossFormVerdict::LeftOut || form.verdict == LossFormVerdict::Warning ||
                   form.verdict == LossFormVerdict::Error) {
            const IssueLevel level = form.verdict == LossFormVerdict::Error     ? IssueLevel::Error
                                     : form.verdict == LossFormVerdict::Warning ? IssueLevel::Warning
                                                                                : IssueLevel::Info;
            AddIssue(config, level, form.message,
                     form.on_last_op ? last_op.node_id : head_loss.id,
                     form.on_last_op ? last_op.node_name : head_loss.name,
                     errors::Compiler::LossPredictionForm);
        }
    }

    // The labels against the model's outputs (TOFIX242 2.7c, TAB-03's compile
    // side), where the compile sees what trains: an in-memory table's label
    // column with no step before the training, read by the run's own label
    // pass. Its refusals are the run start's (a fraction; more different
    // values than outputs). A Parquet table and data a step changes first (a
    // Text Tokenizer, a Row Filter, a binning step): the run start.
    // Whole classes apart: the outputs are the Train classes only
    // (CompileWholeClasses compares them).
    if (dataset_node && loss_node && !config.training_data_needs_pipeline_run &&
        !config.dataset_roles.policy.whole_classes &&
        !DataStepReadsTheSource(nodes, links, dataset_node->id) &&
        config.target.origin == TargetOrigin::DatasetColumn && !config.target.primary_column.empty() &&
        !GraphParquetDataset(config.dataset_name)) {
        if (const auto arrow_dataset = GraphArrowDataset(config.dataset_name)) {
            const std::string refusal =
                CompileLabelRefusal(config, arrow_dataset->GetArrowTable(), config.target.primary_column);
            if (!refusal.empty()) {
                AddIssue(config, IssueLevel::Error, refusal, dataset_node->id, dataset_node->name,
                         errors::Data::ClassLabelMismatch);
            }
        }
    }
    // The Embedding against the token vocabulary (TOFIX242 2.7e, TXT-19): the
    // registered table's own (a tokenized table) as at run start, else the
    // Text Tokenizer's cap on the path, which the real vocabulary may stay below.
    if (!config.sequence_batch.enabled && !saved_pins.named) {
        const bool source_trains = dataset_node && !config.training_data_needs_pipeline_run &&
                                   !DataStepReadsTheSource(nodes, links, dataset_node->id);
        const auto arrow_dataset = source_trains ? GraphArrowDataset(config.dataset_name) : nullptr;
        const auto table = arrow_dataset ? arrow_dataset->GetArrowTable() : nullptr;
        const TokenVocabularyCheck vocabulary = CheckTokenVocabulary(config, table ? table->schema() : nullptr);
        if (!vocabulary.refusal.empty()) {
            AddIssue(config, IssueLevel::Error, vocabulary.refusal, vocabulary.embedding_node_id,
                     vocabulary.embedding_name, errors::Compiler::InvalidParameter);
        }
        if (!vocabulary.warning.empty()) {
            AddIssue(config, IssueLevel::Warning, vocabulary.warning, vocabulary.embedding_node_id,
                     vocabulary.embedding_name, errors::Compiler::InvalidParameter);
        }
        if (!table || !ReadTextTokenVocabulary(*table->schema())) {
            WarnEmbeddingBelowTokenizerCap(config, nodes, training_path_ids);
        }
    }

    // A continuous loss on one label column compares one value per row: the
    // first batch would refuse a wider output.
    if (loss_node && config.target.origin == TargetOrigin::DatasetColumn && UsesContinuousTargetMetrics(config) &&
        !config.is_time_series && !config.sequence_batch.enabled && config.target.width > 0 &&
        config.output_size > 0 && config.output_size != config.target.width && !config.layers.empty()) {
        const CompiledLayer* last = &config.layers.back();
        for (auto it = config.layers.rbegin(); it != config.layers.rend(); ++it) {
            if (it->type == gui::NodeType::Dense || it->type == gui::NodeType::TimeDistributed) {
                last = &*it;
                break;
            }
        }
        const std::string width = std::to_string(config.target.width);
        AddIssue(config, IssueLevel::Error,
                 LossDisplayName(loss_node->type) + " compares the model's " + std::to_string(config.output_size) +
                     " outputs with the label's " + width + (config.target.width == 1 ? " value" : " values") +
                     " per row: set the last layer's units to " + width,
                 last->node_id, last->name, errors::Compiler::LabelOutputShapeMismatch);
    }

    // A time-to-event loss scores one log risk per row.
    if (loss_node && UsesTimeToEventTargets(config) && config.output_size > 1 && !config.layers.empty()) {
        const CompiledLayer* last = &config.layers.back();
        for (auto it = config.layers.rbegin(); it != config.layers.rend(); ++it) {
            if (it->type == gui::NodeType::Dense) {
                last = &*it;
                break;
            }
        }
        AddIssue(config, IssueLevel::Error,
                 LossDisplayName(loss_node->type) + " reads one value per row from the model (its log risk, no "
                     "activation); the model gives " + std::to_string(config.output_size) +
                     ": set the last layer's units to 1",
                 last->node_id, last->name, errors::Compiler::LabelOutputShapeMismatch);
    }

    // === Post-compile sanity checks ===
    // These need the values populated by the layer-extraction passes
    // above, so they live at the end of Compile().

    timing("data_and_layers");
    if (purpose != Purpose::CodeExport) {
        AddBackendPlacementReports(config);
        config.compiler_placement_fingerprint =
            FingerprintPlacementEntries(config.backend_placements);
        FinalizePinMemoryTransferStatus(config);
    }

    // DataSplit ratios should sum to ~1.0. Drift > 0.05 is almost
    // certainly a typo or stale state from the user adjusting one
    // ratio without rebalancing the others.
    if (config.has_data_split) {
        float sum = config.train_ratio + config.val_ratio + config.test_ratio;
        if (std::abs(sum - 1.0f) > 0.05f) {
            std::ostringstream msg;
            msg << "DataSplit ratios sum to " << sum
                << " (expected 1.0) - train=" << config.train_ratio
                << ", val=" << config.val_ratio
                << ", test=" << config.test_ratio;
            AddIssue(config, IssueLevel::Warning, msg.str());
        }
        if (config.val_ratio < 1e-6f && !config.dataset_roles.dev.IsSupplied()) {
            AddIssue(config, IssueLevel::Warning,
                     "Validation split is 0 - training will run without validation metrics",
                     -1,
                     "",
                     errors::Data::InvalidSplit);
        }
    }

    // batch_size must fit in the train set. We can only check the upper
    // bound when the dataset is actually loaded — otherwise the row count
    // is unknown and the existing data_loaded check above already fired.
    if (config.batch_size <= 0) {
        AddIssue(config, IssueLevel::Error,
                 "batch_size must be positive (got " +
                 std::to_string(config.batch_size) + ")",
                 -1,
                 "",
                 errors::Compiler::InvalidParameter);
    } else if (dataset_node && !config.dataset_name.empty()) {
        int64_t total_rows = 0;
        if (auto arrow_ds = GraphArrowDataset(config.dataset_name)) {
            total_rows = arrow_ds->GetNumRows();
        } else if (auto pq_ds = GraphParquetDataset(config.dataset_name)) {
            total_rows = pq_ds->GetNumRows();
        }
        if (total_rows > 0) {
            int64_t train_rows = static_cast<int64_t>(total_rows * config.train_ratio);
            if (config.batch_size > train_rows) {
                AddIssue(config, IssueLevel::Error,
                         "batch_size (" + std::to_string(config.batch_size) +
                         ") is larger than the train split (" +
                         std::to_string(train_rows) + " rows)",
                         -1,
                         "",
                         errors::Memory::BatchTooLarge);
            } else if (config.batch_size > train_rows / 2 && !LossComparesRows(config.loss_type)) {
                AddIssue(config, IssueLevel::Warning,
                         "batch_size (" + std::to_string(config.batch_size) +
                         ") is more than half the train split (" +
                         std::to_string(train_rows) + " rows) - few iterations per epoch",
                         -1,
                         "",
                         errors::Memory::BatchTooLarge);
            }
        }
    }

    ValidateDenseTextVectorizerMaterializerMemory(
        config, nodes, training_path_ids);

    // === Domain detection ===
    // The DataInput node carries file_category (tabular / image / audio /
    // text / timeseries). The owning loader reports its PreprocessingDomain
    // via Domain(file_category) — TabularLoader splits Tabular vs
    // TimeSeries based on the category string; other loaders return a
    // fixed value.
    //
    // Per-domain notes preserved from the pre-refactor code:
    //   - TimeSeries: TimeSeriesWindow runs as a real Cat-1
    //     IPipelineOperator in the materializer pass, NOT as a config
    //     extractor. The compile gate's checks below (label column,
    //     batch size vs row count) run on the pre-materialized CSV —
    //     validating the user's raw column pick, not the post-window
    //     x_0..x_n schema.
    //   - Audio: the graph's Spectrogram / MelSpec / MFCC node gives the
    //     features (config.audio_preprocessing); a graph without one is
    //     refused.
    //   - Text: tokenizing runs only in the Text Tokenizer (or a
    //     vectorizer) operator; text without one is refused.
    if (dataset_node) {
        auto cat_it = dataset_node->parameters.find("file_category");
        const std::string cat = (cat_it != dataset_node->parameters.end())
            ? cat_it->second : std::string();

        if (const auto domain = GraphCategoryPreprocessingDomain(cat)) {
            config.preprocessing_domain = *domain;
        }
        if (TableTokenizedOnTrainingPath(config.preprocessing_domain, nodes, training_path_ids)) {
            config.preprocessing_domain = PreprocessingDomain::Text;
        }
        for (const auto& node : nodes) {
            if (!ContainsWhenFiltered(training_path_ids, node.id)) {
                continue;
            }

            auto node_domain = GetPreprocessingNodeDomain(node.type);
            if (!node_domain ||
                *node_domain == PreprocessingDomain::General ||
                *node_domain == config.preprocessing_domain) {
                continue;
            }
            const bool on_sounds = IsSoundStepNode(node.type) || node.type == gui::NodeType::Pitch;
            if (saved_pins.named && (IsPictureStepNode(node.type) || on_sounds)) {
                const auto is_read = [&](const auto& pin) {
                    return std::find(pin.second.node_ids.begin(), pin.second.node_ids.end(), node.id) != pin.second.node_ids.end();
                };
                const bool gives_a_part = std::any_of(config.fields.begin(), config.fields.end(), [&](const CompiledFieldPin& f) { return f.node_id == node.id; });
                const bool said = std::any_of(config.issues.begin(), config.issues.end(), [&](const ValidationIssue& issue) {
                    return issue.node_id == node.id && issue.level == IssueLevel::Error;
                });
                if (!said && !gives_a_part &&
                    std::none_of(config.loader_pins.pictures.begin(), config.loader_pins.pictures.end(), is_read) &&
                    std::none_of(config.loader_pins.sounds.begin(), config.loader_pins.sounds.end(), is_read))
                    AddIssue(config, IssueLevel::Error,
                             "'" + node.name + "' " + (on_sounds ? "works on sounds" : "changes pictures") +
                                 " before the model reads them: put it right after a pin of type " + (on_sounds ? "Sound" : "Picture") +
                                 " of '" + run_loader->name + "'",
                             node.id, node.name, errors::Compiler::InvalidConnectivity);
                continue;
            }

            std::ostringstream msg;
            msg << "Preprocessing node '" << node.name << "' is for "
                << PreprocessingDomainLabel(*node_domain)
                << " data, but the selected DataInput is "
                << PreprocessingDomainLabel(config.preprocessing_domain)
                << ". Use a matching DataInput category or replace this "
                   "preprocessing node.";
            AddIssue(config, IssueLevel::Error, msg.str(), node.id,
                     node.name, errors::Data::ColumnTypeMismatch);
        }

        // is_image kept as a local for the image-specific checks below
        // (Resize, Augmentation, etc.) — those stay domain-scoped and
        // don't need to move into the loader yet.
        const bool is_image = (cat == "image");

        if (is_image) {

            // Check 1: a Resize node on the training path sets the size
            // every image is decoded at (Data Input only loads, TOFIX129
            // B-9): images of different sizes cannot share a batch.
            const bool has_resize = std::any_of(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
                return node.type == gui::NodeType::Resize && ContainsWhenFiltered(training_path_ids, node.id);
            });
            if (!has_resize) {
                AddIssue(config, IssueLevel::Error,
                         "'" + dataset_node->name + "' gives images, and no Resize sets their size: images of "
                         "different sizes cannot share a batch. Add a Resize after the Data Loader (64 x 64 "
                         "trains fast, 224 x 224 keeps more detail)",
                         dataset_node->id, dataset_node->name, errors::Compiler::ImageNotResized);
            }

            // Check 2: images are [H, W, C]; a Dense as the first layer of the
            // training path has no Flatten before it (config.layers holds the
            // path's layers only). Any Flatten in the graph, on the path or
            // not, passed this check before (TOFIX242 2.7b, TRN-18).
            if (!config.layers.empty() && config.layers.front().type == gui::NodeType::Dense) {
                const auto& first_layer = config.layers.front();
                AddIssue(config, IssueLevel::Error,
                         "'" + first_layer.name + "' is the first layer and the images reach it as height x width x "
                         "channels: put a Flatten before it (or start with a convolution)",
                         first_layer.node_id, first_layer.name, errors::Compiler::TensorShapeMismatch);
            }

            // mixup / cutmix mix the one-hot labels, which only Cross Entropy takes.
            if (config.image_mix_node_id >= 0 &&
                (!config.preprocessing.has_onehot || UsesScalarBinaryTargets(config.loss_type))) {
                const gui::MLNode* mix_node = FindNodeById(config.image_mix_node_id, nodes);
                AddIssue(config, IssueLevel::Error,
                         "mixup and cutmix mix the one-hot labels too: use Cross Entropy as the loss",
                         config.image_mix_node_id, mix_node ? mix_node->name : std::string(),
                         errors::Compiler::TensorShapeMismatch);
            }

            // The Quality Analyzer's cached analysis must match these images
            // at the Resize size; its verdict lists the files to leave out.
            // An unloaded dataset is reported by the data checks instead.
            if (config.image_quality_node_id >= 0 && has_resize &&
                GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Image)) {
                const gui::MLNode* quality = FindNodeById(config.image_quality_node_id, nodes);
                const auto verdict = ImageQualityVerdict(config, nodes);
                const std::string quality_name = quality ? quality->name : std::string();
                if (!verdict) {
                    AddIssue(config, IssueLevel::Error,
                             "Quality Analyzer: this host cannot check the image analysis; train it in the Engine",
                             config.image_quality_node_id, quality_name);
                } else if (!verdict->error.empty()) {
                    AddIssue(config, IssueLevel::Error, "Quality Analyzer: " + verdict->error,
                             config.image_quality_node_id, quality_name);
                } else {
                    AddExcludedFiles(config.excluded_files, verdict->excluded);
                    AddIssue(config, IssueLevel::Info,
                             "Quality Analyzer leaves out " + std::to_string(verdict->rejected) + " of " +
                                 std::to_string(verdict->total) + " images",
                             config.image_quality_node_id, quality_name);
                }
            }

            // The image split as training makes it (TOFIX178 1.5): the counts
            // for the Data Split's card, the report and Data Studio, and the
            // parts that would come out empty. Known once the images are indexed.
            if (GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Image)) {
                CompileImageSplit(config, nodes);
                CheckImageClassesAgainstOutputs(config, *dataset_node);
            }

            // Check 4: Pipeline ordering — Normalize before Resize is
            // almost certainly wrong (normalization stats are scale-
            // dependent). Walk the TOPOLOGICAL order (from links), not
            // the raw node vector (creation order), so the check reflects
            // the actual data flow.
            {
                std::vector<int> topo = TopologicalSort(nodes, links);
                bool seen_normalize = false;
                for (int nid : topo) {
                    if (!ContainsWhenFiltered(training_path_ids, nid)) {
                        continue;
                    }
                    const gui::MLNode* n = FindNodeById(nid, nodes);
                    if (!n) continue;
                    if (n->type == gui::NodeType::Normalize) {
                        seen_normalize = true;
                    }
                    if (n->type == gui::NodeType::Resize && seen_normalize) {
                        AddIssue(config, IssueLevel::Warning,
                                 "Normalize appears before Resize in the pipeline. "
                                 "Normalization is scale-dependent — resizing after "
                                 "normalization gives wrong per-pixel values. Move "
                                 "Resize before Normalize.");
                        break;
                    }
                }
            }
        }
    }

    // Audio features come from a Spectrogram, Mel Spectrogram or MFCC node
    // (Data Input only loads, TOFIX129 B-9).
    if (config.preprocessing_domain == PreprocessingDomain::Audio && config.audio_preprocessing.has_feature_node) {
        CYXWIZ_BUILDER_INFO("GraphCompiler: audio feature extraction driven by graph node (type={})",
                            static_cast<int>(config.audio_preprocessing.feature_type));
    } else if (config.preprocessing_domain == PreprocessingDomain::Audio && dataset_node &&
               !gui::IsPairedSpeechDataInput(*dataset_node)) {
        // No feature node: the model reads the raw waveform (TOFIX251 251.10d).
        AddIssue(config, IssueLevel::Info,
                 "'" + dataset_node->name + "' gives the model the raw waveform: no Spectrogram, Mel Spectrogram or "
                 "MFCC is on the path, so each clip is samples x 1. Open the model with a Conv1D with a stride (a "
                 "learned filter bank), or add a feature node after the Data Loader",
                 dataset_node->id, dataset_node->name);
        const auto on_path = [&](gui::NodeType type) {
            return std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
                return node.type == type && ContainsWhenFiltered(training_path_ids, node.id);
            });
        };
        const auto& sound = config.audio_preprocessing;
        if (const auto augmentation = on_path(gui::NodeType::AudioAugmentation);
            sound.has_augmentation && sound.augmentation.OnFeatures() && augmentation != nodes.end())
            AddIssue(config, IssueLevel::Error,
                     "'" + augmentation->name + "': " + kAudioMasksNeedFeaturesMessage, augmentation->id,
                     augmentation->name, errors::Compiler::InvalidParameter);
        if (const auto normalize = on_path(gui::NodeType::Normalize);
            config.preprocessing.has_normalization && config.preprocessing.norm_statistics == "per_bin" &&
            normalize != nodes.end())
            AddIssue(config, IssueLevel::Error,
                     "'" + normalize->name + "': Per bin scales each feature row (mel band, frequency bin or "
                     "coefficient), and with no Spectrogram, Mel Spectrogram or MFCC the model reads the raw waveform: "
                     "use Per clip (each clip's own samples) or Same for every channel, or add a feature node",
                     normalize->id, normalize->name, errors::Compiler::InvalidParameter);
    }
    // Paired speech is read as features, unaugmented: what the speech
    // batcher refuses at run time is refused here, in its words. Two unread
    // feature nodes are refused above, by name.
    if (const auto& sound = config.audio_preprocessing;
        dataset_node && gui::IsPairedSpeechDataInput(*dataset_node) && !unread_features_refused) {
        if (const std::string refusal = PairedSpeechFeaturesRefusal(sound.has_feature_node, sound.has_augmentation);
            !refusal.empty()) {
            const auto augmentation = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
                return node.type == gui::NodeType::AudioAugmentation && ContainsWhenFiltered(training_path_ids, node.id);
            });
            const gui::MLNode& on =
                sound.has_feature_node && augmentation != nodes.end() ? *augmentation : *dataset_node;
            AddIssue(config, IssueLevel::Error, "'" + on.name + "': " + refusal, on.id, on.name,
                     sound.has_feature_node ? errors::Compiler::UnsupportedTrainingNode
                                            : errors::Compiler::InvalidConnectivity);
        }
    }
    // Each padded part's lengths reach the layers its pin feeds (TOFIX251
    // 251.13): a layer that reads lengths masks by one part's.
    for (const SequenceLengthsClash& clash : SequenceLengthsClashes(config)) {
        const CompiledLayer& layer = config.layers[clash.layer];
        AddIssue(config, IssueLevel::Error,
                 "'" + layer.name + "' is reached by the " + config.fields[clash.first].name + " and the " +
                     config.fields[clash.second].name + " lengths: a layer masks by one.",
                 layer.node_id, layer.name, errors::Compiler::InvalidConnectivity);
    }
    if (saved_pins.named) CheckPinsAgainstModel(*run_loader, config);
    for (const auto& cross : CrossAttentionLengthInputs(config)) {
        if (cross.refusal.empty()) continue;
        const auto& layer = config.layers[cross.layer];
        AddIssue(config, IssueLevel::Error, cross.refusal, layer.node_id, layer.name,
                 errors::Compiler::InvalidConnectivity);
    }
    if (config.preprocessing_domain == PreprocessingDomain::Audio) CheckAudioInputLayers(config, dataset_node);
    CheckAudioNodeOrder(config, nodes, links, training_path_ids);
    if (config.preprocessing_domain == PreprocessingDomain::Audio) CompileAudioGroupedSplit(config, nodes);
    CompileGroupedTable(config, nodes);
    CompileWholeClasses(nodes, links, dataset_node, config);

    if (const auto& sound = config.audio_preprocessing; sound.has_augmentation && sound.spec.sample_rate > 0) {
        const auto augmentation = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
            return node.type == gui::NodeType::AudioAugmentation && ContainsWhenFiltered(training_path_ids, node.id);
        });
        if (const std::string refusal = MadeRoomsRefusal(sound.augmentation, sound.spec.sample_rate);
            !refusal.empty() && augmentation != nodes.end())
            AddIssue(config, IssueLevel::Error, "'" + augmentation->name + "': " + refusal, augmentation->id,
                     augmentation->name, errors::Compiler::InvalidParameter);
    }

    // The labels are read: by every run but one on the sound itself.
    if (const auto clips = GraphAudioClipsOf(config.dataset_name);
        clips && clips->unlabeled && !UsesSoundTargets(config)) {
        const gui::MLNode* input = FindTrainingDataInput(nodes, links);
        const std::string name = input ? input->name : config.dataset_name;
        AddIssue(config, IssueLevel::Error,
                 "'" + name + "' was loaded with No labels, which is for the Noise and Rooms pins of an Audio Augmentation "
                 "and for a model that takes noise out, and the loss of this run reads labels: open it and set Labels "
                 "from to Class folders or a labels CSV",
                 input ? input->id : -1, name, errors::Compiler::InvalidConnectivity);
    }

    // The masks set features to 0 after Normalize: the mean when a per-clip or
    // per-bin Normalize centres them. Without one, 0 is a loud value for dB,
    // log and MFCC features (0 dB is a power of 1), so a mask paints a band
    // instead of hiding one: say so, and what to do.
    if (const auto& sound = config.audio_preprocessing;
        config.preprocessing_domain == PreprocessingDomain::Audio && sound.has_feature_node &&
        sound.has_augmentation && sound.augmentation.OnFeatures() &&
        (sound.feature_type == AudioFeatureType::MFCC || sound.spec.scale != audio::FeatureScale::Linear ||
         (sound.feature_type == AudioFeatureType::KaldiFilterbank && sound.options.kaldi.use_log)) &&
        (!config.preprocessing.has_normalization || config.preprocessing.norm_statistics == "same")) {
        const auto augmentation = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
            return node.type == gui::NodeType::AudioAugmentation && ContainsWhenFiltered(training_path_ids, node.id);
        });
        const std::string kind = sound.feature_type == AudioFeatureType::MFCC ? "MFCC"
                                 : sound.spec.scale == audio::FeatureScale::Decibel ? "dB"
                                                                                   : "log";
        const std::string name = augmentation != nodes.end() ? augmentation->name : std::string("Audio Augmentation");
        AddIssue(config, IssueLevel::Warning,
                 "'" + name + "': its frequency and time masks set the features to 0, and the graph has no "
                 "Normalize that centres them (per clip or per bin) after the feature node. For " + kind +
                 " features 0 is not silence but a loud value (0 dB is a power of 1), so a mask adds a band "
                 "instead of hiding one: add a Normalize with per-clip or per-bin statistics after the feature "
                 "node, or set both mask probabilities to 0",
                 augmentation != nodes.end() ? augmentation->id : -1, name);
    }
    // The spectral values are in Hz: thousands, beside bands of a few tens.
    const auto warn_of_hz = [&](const AudioPreprocessingConfig& sound, bool its_normalize) {
        if (!sound.has_feature_node || !sound.options.frame_values.Spectral() ||
            (its_normalize && config.preprocessing.has_normalization && config.preprocessing.norm_statistics != "same"))
            return;
        const gui::MLNode* feature = FindNodeById(sound.feature_node_id, nodes);
        const std::string name = feature ? feature->name : std::string("The feature node");
        AddIssue(config, IssueLevel::Warning,
                 "'" + name + "' adds frequencies in Hz to every frame, thousands beside values of a few tens, and no "
                 "Normalize brings them to one scale: the model would learn from little else. Add a Normalize with "
                 "Per bin (or Per clip) after it",
                 sound.feature_node_id, name);
    };
    if (config.preprocessing_domain == PreprocessingDomain::Audio) warn_of_hz(config.audio_preprocessing, true);
    for (const auto& [pin, sounds] : config.loader_pins.sounds) warn_of_hz(sounds.features, config.preprocessing.norm_part == pin);

    // Data Input only loads text (TOFIX129 B-8); a node turns it into
    // numbers: a Text Tokenizer (ids), a TF-IDF or Count vectorizer, or Word
    // Embeddings. Without one on the training path the model would get raw
    // strings.
    if (config.preprocessing_domain == PreprocessingDomain::Text && dataset_node) {
        const bool text_to_numbers = std::any_of(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) {
            return ContainsWhenFiltered(training_path_ids, node.id) && MakesNumbersOfText(node.type);
        });
        if (!text_to_numbers) {
            AddIssue(config, IssueLevel::Error,
                     "'" + dataset_node->name + "' gives text, and nothing turns it into numbers before the "
                     "model: add a Text Tokenizer after it (or a TF-IDF / Count vectorizer)",
                     dataset_node->id, dataset_node->name, errors::Compiler::TextNotTokenized);
        }
    }

    // Import rebuilds weights/architecture; training previews require live data
    // only when compiling a training run. All training callers retain validation.
    if (const gui::MLNode* loader_node = FindFirstReachableNodeOfType(
            nodes, data_path, gui::NodeType::DataLoader);
        loader_node && purpose == Purpose::Training) {
        try {
            config.generation_preview = ParseTrainingGenerationPreview(loader_node->parameters);
            auto& preview = config.generation_preview;
            if (preview.enabled) {
                if (!config.sequence_batch.create_causal_lm_targets)
                    throw std::invalid_argument("Generation previews require causal next-token targets");
                auto dataset = GraphArrowDataset(config.dataset_name);
                auto metadata = dataset ? dataset->GetSchema()->metadata() : nullptr;
                // A Tokenizer in causal_windows mode makes the windows when Train
                // prepares the data, after this check; the run then takes the
                // vocabulary and context from them
                // (ApplySequenceBatcherBuildResultToTrainingConfig, TOFIX124 B10).
                const gui::MLNode* windows = FindFirstReachableNodeOfType(
                    nodes, data_path, gui::NodeType::TextTokenizer);
                const auto window_param = [&windows](const char* key) {
                    const auto it = windows->parameters.find(key);
                    return it == windows->parameters.end() ? std::string() : it->second;
                };
                if (windows && window_param("output_mode") != "causal_windows")
                    windows = nullptr;
                const bool windows_made_later =
                    windows && (!metadata || metadata->FindKey("cyxwiz.token_windows.version") < 0);
                if (windows_made_later) {
                    const int window_length = TextTokenizerLength(*windows);
                    if (config.sequence_batch.max_sequence_length > 0 &&
                        window_length != config.sequence_batch.max_sequence_length)
                        throw std::invalid_argument("Generation preview context differs from training context: '" +
                                                    windows->name + "' makes windows of " + std::to_string(window_length) +
                                                    " tokens, the Data Loader trains on " +
                                                    std::to_string(config.sequence_batch.max_sequence_length));
                    AddIssue(config, IssueLevel::Info,
                             "Generation previews decode with the vocabulary '" + windows->name +
                                 "' builds when Train prepares the data",
                             loader_node->id, loader_node->name, errors::Compiler::InvalidParameter);
                }
                auto get = [&](const char* key) -> std::string {
                    if (!metadata) throw std::invalid_argument("Generation previews require an Arrow token-window dataset with vocabulary metadata");
                    auto value = metadata->Get(key);
                    if (!value.ok()) throw std::invalid_argument(std::string("Generation preview missing metadata: ") + key);
                    return *value;
                };
                if (!windows_made_later) {
                    if (get("cyxwiz.token_windows.version") != "1")
                        throw std::invalid_argument("Generation preview token-window version is unsupported");
                    preview.vocabulary_artifact = get("cyxwiz.token_windows.vocabulary");
                    const auto type = get("cyxwiz.token_windows.tokenizer_type");
                    if (type!="0" && type!="1" && type!="2" && type!="3")
                        throw std::invalid_argument("Generation preview tokenizer strategy is invalid");
                    preview.tokenizer_type = type[0]-'0';
                    const auto lowercase = get("cyxwiz.token_windows.lowercase");
                    if (lowercase!="true" && lowercase!="false") throw std::invalid_argument("Generation preview lowercase metadata is invalid");
                    preview.lowercase = lowercase=="true";
                    const auto context = get("cyxwiz.token_windows.context");
                    size_t consumed=0;
                    preview.context = std::stoi(context,&consumed);
                    if(consumed!=context.size() || preview.context<2 || preview.context>65536 ||
                       (config.sequence_batch.max_sequence_length > 0 &&
                        preview.context != config.sequence_batch.max_sequence_length))
                        throw std::invalid_argument("Generation preview context differs from training context");
                }
            }
        } catch (const std::exception& error) {
            AddIssue(config, IssueLevel::Error, error.what(),
                     loader_node->id, loader_node->name, errors::Compiler::InvalidParameter);
        }
    }

    // The model builder's spatial section rules (layer order, Flatten, shared
    // PReLU slope): reported here so the graph shows them before training.
    // Skipped when the graph already has errors, which these would repeat.
    // Reports a section rule's "index N" on that layer's node.
    const auto report_layer_rule = [&config](const std::string& message) {
        int node_id = -1;
        std::string node_name;
        const auto at = message.find("index ");
        if (at != std::string::npos) {
            const size_t index = std::strtoul(message.c_str() + at + 6, nullptr, 10);
            if (index < config.layers.size()) {
                node_id = config.layers[index].node_id;
                node_name = config.layers[index].name;
            }
        }
        AddIssue(config, IssueLevel::Error, message, node_id, node_name,
                 errors::Compiler::TensorShapeMismatch);
    };
    std::optional<SequenceConvSection> sequence_section;
    if (!config.HasErrors()) {
        sequence_section = ResolveSequenceConvSection(config);
        CheckSequencePaths(config);
        if (!config.HasErrors()) CheckShortestClipSteps(config);
    }
    if (!config.HasErrors()) {
        // The volume section (TOFIX140 Group C): Conv3D runs on [D,H,W,C]
        // volume rows from the model input to the Flatten that hands each
        // sample to Dense; only Conv3D, activations and Dropout run inside it.
        bool in_volume = false;
        bool rows_untouched = true;  // only activations / Dropout so far
        for (size_t i = 0; i < config.layers.size() && !config.HasErrors(); ++i) {
            const auto& layer = config.layers[i];
            if (layer.type == gui::NodeType::Output) continue;
            if (layer.type == gui::NodeType::Conv3D) {
                if (!in_volume && !rows_untouched) {
                    AddIssue(config, IssueLevel::Error,
                             layer.name + " runs on the model's [D, H, W, C] input rows: make it the first "
                             "model layer or put it after another Conv3D",
                             layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
                }
                in_volume = true;
                continue;
            }
            if (spatial::IsShapePreservingLayer(layer.type)) continue;
            rows_untouched = false;
            if (!in_volume) continue;
            if (layer.type == gui::NodeType::Flatten) {
                in_volume = false;
                continue;
            }
            AddIssue(config, IssueLevel::Error,
                     layer.name + " cannot take Conv3D's [D, H, W, C] volume: only Conv3D, activations and "
                     "Dropout run on volumes, so end the section with Flatten before it",
                     layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
        }
        if (in_volume && !config.HasErrors()) {
            AddIssue(config, IssueLevel::Error,
                     "End the Conv3D section with Flatten before Dense and the loss",
                     config.layers.back().node_id, config.layers.back().name,
                     errors::Compiler::TensorShapeMismatch);
        }
    }
    // A layer stack that opens with a Reshape / View of the rows to [H, W, C]
    // before a convolution or pooling reads each row as an image (a CSV of
    // pixel columns: MNIST's 784 as 28 x 28 x 1). Rows are already in
    // height, width, channel order, so the Reshape is the data's shape.
    // A branched graph (a residual Add) does the same when the Reshape alone
    // reads the Data node's rows (another reader of the rows would then get
    // images): the graph plan's edges out of it start at the data pin (ORA-27).
    const bool layer_stack = !config.RunsOnGraphRuntime();
    const auto reads_data_rows = [&config](const CompiledLayer& layer) {
        const auto& plan = config.graph_plan;
        if (!plan.available) return false;
        bool fed_by_data = false;
        size_t data_readers = 0;
        for (const auto& edge : plan.edges) {
            const bool from_data = edge.from_node_id == plan.data_node_id && edge.from_pin_id == plan.data_pin_id;
            if (from_data) ++data_readers;
            if (edge.to_node_id == layer.node_id && from_data) fed_by_data = true;
        }
        return fed_by_data && data_readers == 1;
    };
    if (!config.HasErrors() && config.layers.size() >= 2 && (layer_stack || reads_data_rows(config.layers.front()))) {
        const CompiledLayer first = config.layers.front();
        const gui::NodeType next = config.layers[1].type;
        const bool reshape = first.type == gui::NodeType::Reshape || first.type == gui::NodeType::View;
        size_t input_elements = 0, output_elements = 0;
        if (reshape && first.output_shape.size() == 3) {
            try {
                if (!first.input_shape.empty()) input_elements = ShapeElementCount(first.input_shape);
                output_elements = ShapeElementCount(first.output_shape);
            } catch (const std::overflow_error& error) {
                AddIssue(config, IssueLevel::Error, first.name + " " + error.what(),
                         first.node_id, first.name, errors::Compiler::TensorShapeMismatch);
                return config;
            }
        }
        // Before the data is loaded the rows' width is unknown; the data's
        // compile checks it.
        // Audio features, [frames, bins], are as many values in the same order.
        const bool rows_fit = first.input_shape.empty() ||
                              ((first.input_shape.size() == 1 || ReadsFrameSequences(config)) &&
                               input_elements == output_elements);
        if (reshape && rows_fit && first.output_shape.size() == 3 &&
            (spatial::IsSpatialLayer(next) || spatial::IsGlobalPoolLayer(next))) {
            config.input_shape = first.output_shape;
            config.input_size = output_elements;
            config.layers.erase(config.layers.begin());
            if (!layer_stack) {
                auto& plan = config.graph_plan;
                plan.nodes.erase(std::remove_if(plan.nodes.begin(), plan.nodes.end(),
                                                [&](const CompiledGraphNode& node) { return node.node_id == first.node_id; }),
                                 plan.nodes.end());
                plan.edges.erase(std::remove_if(plan.edges.begin(), plan.edges.end(),
                                                [&](const CompiledGraphEdge& edge) { return edge.to_node_id == first.node_id; }),
                                 plan.edges.end());
                for (auto& edge : plan.edges) {
                    if (edge.from_node_id != first.node_id) continue;
                    edge.from_node_id = plan.data_node_id;
                    edge.from_pin_id = plan.data_pin_id;
                }
            }
            AddIssue(config, IssueLevel::Info,
                     first.name + " reads each row of " + std::to_string(output_elements) + " values as a [" +
                         ShapeListText(first.output_shape) + "] image (height, width, channel order)",
                     first.node_id, first.name);
        }
    }
    // A layer stack runs convolutions only in its opening image section: one
    // further in (after a Dense, a Flatten) is refused here, not at Train.
    if (!config.HasErrors() && layer_stack && !UsesSpatialSequentialInput(config)) {
        for (const auto& layer : config.layers) {
            const bool image_layer = layer.type == gui::NodeType::Conv2D || layer.type == gui::NodeType::DepthwiseConv2D ||
                                     layer.type == gui::NodeType::ConvTranspose2D || layer.type == gui::NodeType::MaxPool2D ||
                                     layer.type == gui::NodeType::AvgPool2D;
            if (!image_layer) continue;
            AddIssue(config, IssueLevel::Error,
                     layer.name + " needs image-shaped rows from the start of the model: read an image dataset, or "
                     "put a Reshape to [H, W, C] first (784 pixel columns: 28,28,1)",
                     layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
            break;
        }
    }
    // A pin's pictures come as they are, and a Dense reads rows of numbers.
    if (!config.HasErrors() && !config.loader_pins.pictures.empty()) {
        for (const auto& layer : config.layers) {
            if (layer.type != gui::NodeType::Dense || layer.input_shape.size() != 3) continue;
            AddIssue(config, IssueLevel::Error,
                     "'" + layer.name + "' reads rows of numbers, and it gets pictures as height x width x channels: put a Flatten before it",
                     layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
            break;
        }
    }
    MarkPictureNodes(config);
    if (!config.HasErrors()) {
        // A global pool ends a spatial ([H,W,C]) or Conv1D ([L,C]) section,
        // or pools a sequence's steps (sequence_pool_layers.h).
        for (size_t i = 0; i < config.layers.size(); ++i) {
            const auto& layer = config.layers[i];
            const bool attentive = layer.type == gui::NodeType::AttentivePool;
            if (!attentive && !spatial::IsGlobalPoolLayer(layer.type)) continue;
            if (!attentive) {
                try {
                    GlobalPoolStatistic(layer.type, layer.parameters);
                } catch (const std::invalid_argument& error) {
                    AddIssue(config, IssueLevel::Error, layer.name + ": " + error.what(), layer.node_id, layer.name,
                             errors::Compiler::InvalidParameter);
                    continue;
                }
            }
            if (attentive || PoolsSequenceSteps(config, i)) {
                // The batches carry each row's length and they do not reach
                // the pool: it pools the padding too (TOFIX251 251.10a R10a-1).
                if (const auto stop = SequenceLengthsStop(config, i)) {
                    AddIssue(config, IssueLevel::Warning,
                             "'" + layer.name + "' pools every step of each row, the padding included: the batches "
                             "carry each row's length, but " + LengthsStopText(config, i, *stop) +
                                 ". Pool before that layer, or give rows of one length",
                             layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
                }
                continue;
            }
            if (sequence_section && sequence_section->close_index == i) continue;
            // Behind the pins of a Data Loader ResolveSpatialSequentialHead says where it may stand.
            if (config.HasFields() && layer.input_shape.size() == 3) continue;
            const bool after_spatial =
                i == 0 ? UsesSpatialSequentialInput(config)
                       : spatial::IsSpatialLayer(config.layers[i - 1].type, config.layers[i - 1].input_shape) ||
                             spatial::IsShapePreservingLayer(config.layers[i - 1].type);
            if (!UsesSpatialSequentialInput(config) || !after_spatial) {
                AddIssue(config, IssueLevel::Error,
                         layer.name + " pools each channel of an [H,W,C] or [L,C] sample, or each feature of a "
                         "sequence over its steps: place it after a convolution, pooling or normalisation layer "
                         "(and their activations), or on audio features, an Embedding, a recurrent layer that "
                         "returns its sequences, an attention or Transformer layer, before Dense",
                         layer.node_id, layer.name, errors::Compiler::TensorShapeMismatch);
            }
        }
    }
    if (!config.HasErrors()) {
        try {
            ResolveSpatialSequentialHead(config);
        } catch (const std::invalid_argument& error) {
            report_layer_rule(error.what());
        }
    }

    // Normalize from the training rows on data it cannot measure: refused
    // here, with the words the run start would give (normalize_from_training.h).
    // Audio is refused already where the node is read (ExtractImageNormalize):
    // the same words are not given twice.
    if (config.preprocessing.has_normalization && config.preprocessing.norm_statistics == "training") {
        const std::string refusal = NormalizeMeasureRefusal(config.dataset_roles.train.storage_kind,
                                                            config.sequence_batch.enabled, sparse_features);
        const bool said = std::any_of(config.issues.begin(), config.issues.end(), [&](const ValidationIssue& i) {
            return i.node_id == config.preprocessing.norm_node_id && i.message == refusal;
        });
        if (!refusal.empty() && !said) {
            const auto* normalize = FindNodeById(config.preprocessing.norm_node_id, nodes);
            AddIssue(config, IssueLevel::Error, refusal, config.preprocessing.norm_node_id,
                     normalize ? normalize->name : std::string("Normalize"), errors::Compiler::InvalidParameter);
        }
    }

    // A table's columns before training (owner 2026-12-19, TOFIX270 gap 20
    // B): a bounded sample of a loaded training table, in memory or on disk
    // (TableColumnSampleOf, kept per dataset), taken whether or not the graph
    // has a Normalize yet, so the first new Normalize finds it too; with
    // Normalize from the training rows, the run start's note on the columns'
    // spreads, or on columns of one kind with Each column. When the steps
    // before the Split make the training table, the table a run of them made
    // while it is still current. Nothing when no such table is held or it is
    // not loaded: the run start still says it. A table on disk is read only
    // when ReadTableFiles is on (the canvas's background compile); otherwise
    // only its profile or a sample kept before counts. Said beside the graph's other issues: it is about the
    // table's columns, so a graph still being built (a reconstruction graph
    // with no label, say) gets it too.
    if (dataset_node && config.preprocessing_domain == PreprocessingDomain::Tabular && !config.is_time_series) {
        const auto sample = TableColumnSampleOf(nodes, links, *dataset_node, read_table_files_);
        if (sample) CheckAnswersAreShares(*sample, config);
        if (sample && config.preprocessing.has_normalization && config.preprocessing.norm_statistics == "training") {
            // Of a Data Loader with pins, the columns of the pin it scales.
            const std::vector<bool> read = ColumnsOfPart(config, config.preprocessing.norm_part, sample->names);
            std::vector<ColumnSpread> columns;
            std::vector<std::string> names;
            for (size_t i = 0; i < read.size(); ++i) {
                if (!read[i]) continue;
                columns.push_back(sample->columns[i]);
                names.push_back(sample->names[i]);
            }
            const std::string note = NormalizeColumnsNote(columns, names, config.preprocessing.norm_per_column);
            if (!note.empty()) {
                const auto* normalize = FindNodeById(config.preprocessing.norm_node_id, nodes);
                AddIssue(config, IssueLevel::Warning, note, config.preprocessing.norm_node_id,
                         normalize ? normalize->name : std::string("Normalize"), errors::Compiler::GenericIssue);
            }
        }
    }

    // Final verdict: is_valid is the absence of any Error-level issue.
    // Warnings and Info don't block training.
    config.is_valid = !config.HasErrors();
    config.error_message = JoinErrorMessages(config.issues);

    CYXWIZ_BUILDER_INFO("GraphCompiler: Compiled {} layers, input_size={}, output_size={}, "
                 "issues: {} errors / {} warnings / {} info, valid={}",
                 config.layers.size(), config.input_size, config.output_size,
                 config.CountIssues(IssueLevel::Error),
                 config.CountIssues(IssueLevel::Warning),
                 config.CountIssues(IssueLevel::Info),
                 config.is_valid);
    // The background compile of the canvas shows its issues on the nodes,
    // links and Properties card instead of repeating them after every edit.
    for (const auto& issue : config.issues) {
        if (g_quiet_build_log) break;
        const std::string prefix =
            std::string("  [") + IssueLevelLabel(issue.level) + "] " +
            (issue.node_name.empty() ? "" : ("[" + issue.node_name + "] ")) +
            (issue.error_code.empty() ? "" : ("[" + issue.error_code + "] ")) +
            issue.message;
        switch (issue.level) {
            case IssueLevel::Error:
                spdlog::error("{}", prefix);
                break;
            case IssueLevel::Warning:
                spdlog::warn("{}", prefix);
                break;
            case IssueLevel::Info:
                CYXWIZ_BUILDER_INFO("{}", prefix);
                break;
        }
    }
    if (!config.backend_placements.empty()) {
        const auto summary = config.SummarizeBackendPlacements();
        CYXWIZ_BUILDER_INFO(
            "GraphCompiler: Backend placement plan: total={}, gpu={}, cpu={}, mixed={}, risk={}, unsupported={}, unknown={}",
            summary.total,
            summary.gpu,
            summary.cpu,
            summary.mixed,
            summary.risk,
            summary.unsupported,
            summary.unknown);
        CYXWIZ_BUILDER_INFO(
            "GraphCompiler: Backend placement fingerprint={}",
            config.compiler_placement_fingerprint);
        for (const auto& placement : config.backend_placements) {
            CYXWIZ_BUILDER_INFO("  [{}] {} '{}' -> expected={}, fallback={}, reason={}",
                         placement.status,
                         placement.node_type,
                         placement.node_name,
                         placement.expected_backend,
                         placement.fallback_backend.empty() ? "none" : placement.fallback_backend,
                         placement.reason_code);
        }
    }

    timing("placement_and_final_validation");
    std::ostringstream timing_text;
    for (const auto& [name, elapsed] : stage_ms) timing_text << name << "=" << elapsed << "ms ";
    CYXWIZ_BUILDER_INFO("GraphCompiler timing: thread={} total_ms={:.3f} {}",
        std::hash<std::thread::id>{}(std::this_thread::get_id()),
        std::chrono::duration<double, std::milli>(stage_start-compile_started).count(), timing_text.str());
    return config;
}

bool GraphCompiler::ValidateGraph(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    std::string& error)
{
    // Check for empty graph
    if (nodes.empty()) {
        error = "Graph is empty - add nodes to create a model";
        return false;
    }

    // Check for dataset input
    if (!FindTrainingDataInput(nodes, links)) {
        error = "Graph must have a DataInput node";
        return false;
    }

    // Check for at least one model layer
    bool has_model_layer = false;
    for (const auto& node : nodes) {
        if (IsModelLayer(node.type) || IsTrainableExtensionLayer(node)) {
            has_model_layer = true;
            break;
        }
    }
    if (!has_model_layer) {
        error = "Graph must have at least one model layer (Dense, Conv2D, etc.)";
        return false;
    }

    // Check for loss function
    if (!FindLossNode(nodes)) {
        error = "Graph must have a loss function (MSELoss or CrossEntropyLoss)";
        return false;
    }

    // Check for optimizer
    if (!FindOptimizerNode(nodes)) {
        error = "Graph must have an optimizer connected to its training loss";
        return false;
    }

    // Check for cycles
    if (HasCycle(nodes, links)) {
        error = "Graph contains a cycle - remove circular connections";
        return false;
    }

    return true;
}

std::vector<int> GraphCompiler::TopologicalSort(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links)
{
    // Build adjacency list and in-degree count
    std::map<int, std::vector<int>> adj;
    std::map<int, int> in_degree;

    for (const auto& node : nodes) {
        adj[node.id] = {};
        in_degree[node.id] = 0;
    }

    for (const auto& link : links) {
        adj[link.from_node].push_back(link.to_node);
        in_degree[link.to_node]++;
    }

    // Kahn's algorithm
    std::queue<int> queue;
    for (const auto& node : nodes) {
        if (in_degree[node.id] == 0) {
            queue.push(node.id);
        }
    }

    std::vector<int> sorted;
    while (!queue.empty()) {
        int node_id = queue.front();
        queue.pop();
        sorted.push_back(node_id);

        for (int neighbor : adj[node_id]) {
            in_degree[neighbor]--;
            if (in_degree[neighbor] == 0) {
                queue.push(neighbor);
            }
        }
    }

    return sorted;
}

const gui::MLNode* GraphCompiler::FindNodeById(int id, const std::vector<gui::MLNode>& nodes) const {
    for (const auto& node : nodes) {
        if (node.id == id) return &node;
    }
    return nullptr;
}

std::vector<int> GraphCompiler::GetConnectedNodes(
    int from_node_id,
    const std::vector<gui::NodeLink>& links) const
{
    std::vector<int> connected;
    for (const auto& link : links) {
        if (link.from_node == from_node_id) {
            connected.push_back(link.to_node);
        }
    }
    return connected;
}

std::vector<int> GraphCompiler::GetInputNodes(
    int to_node_id,
    const std::vector<gui::NodeLink>& links) const
{
    std::vector<int> inputs;
    for (const auto& link : links) {
        if (link.to_node == to_node_id) {
            inputs.push_back(link.from_node);
        }
    }
    return inputs;
}

GraphLoopSettings GraphCompiler::ReadLoopSettings(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links) const {
    GraphLoopSettings settings;
    const gui::MLNode* dataset_node = FindTrainingDataInput(nodes, links);
    if (!dataset_node) return settings;
    const gui::MLNode* loader = FindFirstReachableNodeOfType(
        nodes, CollectReachableNodeIds(dataset_node->id, links), gui::NodeType::DataLoader);
    if (!loader) return settings;
    settings.from_data_loader = true;
    const auto read = [&](const char* key, int& value) {
        const auto it = loader->parameters.find(key);
        if (it == loader->parameters.end()) return;
        try {
            value = std::stoi(it->second);
        } catch (const std::exception&) {
        }
    };
    read("batch_size", settings.batch_size);
    read("epochs", settings.epochs);
    return settings;
}

std::string DatasetNameFromNode(const gui::MLNode& node) {
    auto it = node.parameters.find("dataset_name");
    if (it != node.parameters.end() && !it->second.empty()) {
        return it->second;
    }
    it = node.parameters.find("dataset");
    return it != node.parameters.end() ? it->second : std::string{};
}

bool TextTokenizerOnTrainingPath(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const gui::MLNode* dataset_node = FindTrainingDataInput(nodes, links);
    const std::unordered_set<int> reachable =
        dataset_node ? CollectReachableNodeIds(dataset_node->id, links) : std::unordered_set<int>{};
    const std::unordered_set<int> path =
        TrainingPathIds(dataset_node, reachable, TrainingLossNodes(nodes, reachable), links);
    return TableTokenizedOnTrainingPath(PreprocessingDomain::Tabular, nodes, path);
}

std::shared_ptr<const TableColumnSample> TableColumnSampleOf(const std::vector<gui::MLNode>& nodes,
                                                             const std::vector<gui::NodeLink>& links,
                                                             const gui::MLNode& data_input, bool read_files) {
    // A Data Input with no or an unknown file_category reads as a table, as
    // Compile's domain does.
    const DatasetModality modality = DatasetModalityFromNode(data_input);
    if (modality != DatasetModality::Tabular && modality != DatasetModality::Unknown) return nullptr;
    const std::unordered_set<int> reachable = CollectReachableNodeIds(data_input.id, links);
    // The table training reads: the Data Input's, or when steps before the
    // Split make it, the one a run of those steps made while it is still
    // current (HeldTrainingInputTable); none held, nothing to look at.
    std::string name = DatasetNameFromNode(data_input);
    if (const gui::MLNode* split = FindFirstReachableNodeOfType(nodes, reachable, gui::NodeType::DataSplit)) {
        bool needs_pipeline_run = false;
        FindDatasetSourceConnectedToSplitInput(nodes, links, *split, "Training Dataset", nullptr, nullptr,
                                               &needs_pipeline_run);
        if (needs_pipeline_run) name = HeldTrainingInputTable(nodes, links);
        if (name.empty()) return nullptr;
    }
    // A table in memory, or on disk (Parquet).
    const auto dataset = GraphArrowDataset(name);
    const auto table = dataset ? dataset->GetArrowTable() : nullptr;
    const auto file = table ? nullptr : GraphParquetDataset(name);
    const auto schema = table ? table->schema() : file ? file->GetSchema() : nullptr;
    if (!schema) return nullptr;
    // The targets, as the batchers read them (TrainingTargetColumns): the
    // label, and a time-to-event loss's event column. No label named ("(none)",
    // a reconstruction run): every numeric column is a feature, as training
    // reads it (TrainingInputSize). A label the table lacks: nothing to
    // sample, Compile refuses the run.
    const std::string label = RequestedLabelColumn(data_input, nodes, reachable);
    const int label_index = label.empty() ? -1 : schema->GetFieldIndex(label);
    if (!label.empty() && label_index < 0) return nullptr;
    std::vector<int> targets;
    if (label_index >= 0) targets.push_back(label_index);
    const std::string event = RequestedEventColumn(data_input, nodes, reachable);
    const auto losses = TrainingLossNodes(nodes, reachable);
    const bool time_to_event = std::any_of(losses.begin(), losses.end(), [](const gui::MLNode* loss) {
        return IsTimeToEventLossType(loss->type);
    });
    if (label_index >= 0 && !event.empty() && time_to_event) {
        const int event_index = schema->GetFieldIndex(event);
        if (event_index >= 0 && event_index != label_index) targets.push_back(event_index);
    }
    std::vector<std::string> excluded;
    for (const auto& kept_out :
         RoleKeptOutColumns(data_input, label_index >= 0 ? schema->field(label_index)->name() : std::string(), nullptr))
        excluded.push_back(kept_out.first);
    KeepOutWeightColumn(FindFirstReachableNodeOfType(nodes, reachable, gui::NodeType::DataLoader), label, excluded);
    const auto features = NumericBatchFeatureColumnNames(schema, targets, kSplitPartitionColumn, excluded);
    return table ? SampleTableColumns(name, table, features)
                 : SampleParquetColumns(name, file, features, read_files);
}

const gui::MLNode* FindTrainingDataInput(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links) {
    // Modern graphs assign the Training role exclusively through the named
    // Data Split input. Prefer that topology before any legacy fallback so a
    // stale Data Input `dataset_role` parameter cannot select the run source.
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataSplit ||
            !SplitReachesLoss(node, nodes, links)) {
            continue;
        }
        if (const auto* training_source =
                FindDatasetSourceConnectedToSplitInput(
                    nodes, links, node, "Training Dataset")) {
            return training_source;
        }
    }

    // What an Audio Augmentation's Noise and Rooms pins read are no rows of
    // the run.
    const std::unordered_set<int> recordings = RecordingsInputIds(nodes, links);
    const gui::MLNode* first_source = nullptr;
    const gui::MLNode* first_connected_source = nullptr;
    for (const auto& node : nodes) {
        if (!IsDatasetSourceType(node.type) || recordings.count(node.id)) {
            continue;
        }

        if (!first_source) {
            first_source = &node;
        }

        if (!HasOutgoingLink(node.id, links)) {
            continue;
        }

        if (!first_connected_source) {
            first_connected_source = &node;
        }

        const auto reachable = CollectReachableNodeIds(node.id, links);
        for (const auto& candidate : nodes) {
            if (IsLossNode(candidate) &&
                reachable.count(candidate.id) > 0) {
                return &node;
            }
        }
    }
    return first_connected_source ? first_connected_source : first_source;
}

const gui::MLNode* GraphCompiler::FindLossNode(const std::vector<gui::MLNode>& nodes) const {
    for (const auto& node : nodes) {
        if (IsLossNode(node)) {
            return &node;
        }
    }
    return nullptr;
}

const gui::MLNode* GraphCompiler::FindOptimizerNode(const std::vector<gui::MLNode>& nodes) const {
    for (const auto& node : nodes) {
        if (IsSupportedOptimizerNodeType(node.type)) {
            return &node;
        }
    }
    return nullptr;
}

const gui::MLNode* GraphCompiler::FindOutputNode(const std::vector<gui::MLNode>& nodes) const {
    for (const auto& node : nodes) {
        if (IsOutputNodeType(node.type)) {
            return &node;
        }
    }
    return nullptr;
}

// A trainable extension node with the layer role (a Python or plugin Dense,
// for example) is a model layer for the graph's checks, as the built-in one
// is; extension activations, like built-in ones, are not (TOFIX125).
bool GraphCompiler::IsModelNode(const gui::MLNode& node) const {
    switch (RegisteredCategory(node)) {
        case gui::NodeCategory::Layers:
        case gui::NodeCategory::Activation:
        case gui::NodeCategory::Pooling:
        case gui::NodeCategory::Normalization:
        case gui::NodeCategory::Attention:
        case gui::NodeCategory::Recurrent:
        case gui::NodeCategory::ShapeOps:
        case gui::NodeCategory::MergeOps:
        case gui::NodeCategory::Upsampling:
        case gui::NodeCategory::Regularization:
            return true;
        default:
            return IsModelLayer(node.type) || IsTrainableExtensionLayer(node);
    }
}

bool GraphCompiler::IsTrainableExtensionLayer(const gui::MLNode& node) const {
    if (node.type != gui::NodeType::PluginCustom) return false;
    const auto descriptor = ExtensionNodeRegistry::Instance().Find(node.extension_type_id);
    return descriptor && descriptor->kind == ExtensionNodeKind::TensorLayer &&
           descriptor->role == ExtensionLayerRole::Layer;
}

bool GraphCompiler::IsModelLayer(gui::NodeType type) const {
    if (IsPipelineUnsupportedSequentialModelLayer(type)) {
        return true;
    }

    switch (type) {
        case gui::NodeType::Dense:
        case gui::NodeType::Conv1D:
        case gui::NodeType::Conv2D:
        case gui::NodeType::Conv3D:
        case gui::NodeType::DepthwiseConv2D:
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D:
        case gui::NodeType::MaxPool1D:
        case gui::NodeType::AvgPool1D:
        case gui::NodeType::GlobalMaxPool:
        case gui::NodeType::GlobalAvgPool:
        case gui::NodeType::AttentivePool:
        case gui::NodeType::CosineDense:
        case gui::NodeType::AdaptiveAvgPool:
        case gui::NodeType::Flatten:
        case gui::NodeType::Reshape:
        case gui::NodeType::View:
        case gui::NodeType::Permute:
        case gui::NodeType::Squeeze:
        case gui::NodeType::Unsqueeze:
        case gui::NodeType::TensorBroadcastTo:
        case gui::NodeType::TensorExpand:
        case gui::NodeType::TensorIndexSelect:
        case gui::NodeType::TensorAbs:
        case gui::NodeType::TensorExp:
        case gui::NodeType::TensorLog:
        case gui::NodeType::TensorSqrt:
        case gui::NodeType::TensorSign:
        case gui::NodeType::TensorPow:
        case gui::NodeType::TensorClip:
        case gui::NodeType::TensorCompare:
        case gui::NodeType::TensorLogicalMask:
        case gui::NodeType::TensorSum:
        case gui::NodeType::TensorMean:
        case gui::NodeType::TensorMax:
        case gui::NodeType::TensorMin:
        case gui::NodeType::TensorProd:
        case gui::NodeType::TensorVar:
        case gui::NodeType::TensorStd:
        case gui::NodeType::Dropout:
        case gui::NodeType::BatchNorm:
        case gui::NodeType::LayerNorm:
        case gui::NodeType::GroupNorm:
        case gui::NodeType::InstanceNorm:
        case gui::NodeType::SqueezeExcitation:
        case gui::NodeType::PReLU:  // learned slopes: a layer, not an inline activation
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::CrossAttention:
        case gui::NodeType::LinearAttention:
        case gui::NodeType::LengthRegulator:
        case gui::NodeType::MonotonicAlignment:
        case gui::NodeType::DurationAverage:
        case gui::NodeType::ApplyMask:
        case gui::NodeType::PairedEmbeddings:
        case gui::NodeType::ConvTranspose2D:
        case gui::NodeType::Upsample:
        case gui::NodeType::PixelShuffle:
        case gui::NodeType::Embedding:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::PositionalEncoding:
        case gui::NodeType::CyxTransformerDecoder:
        case gui::NodeType::TransformerDecoder:
        // Recurrent layers — required for text/time-series models.
        // Omitting them here caused the LSTM smoke test to silently
        // drop the LSTM node from `config_.layers`, leaving
        // training_executor to feed [batch, seq, embed] straight into
        // a Dense layer sized for [batch, seq*embed] — runtime shape
        // mismatch and crash.
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN:
        case gui::NodeType::TimeDistributed:
            return true;
        default:
            return false;
    }
}

bool GraphCompiler::IsActivation(gui::NodeType type) const {
    return IsExecutableActivationNode(type);
}

// ---------------------------------------------------------------------------
// Table-driven preprocessing registry
//
// Each entry maps a NodeType to a preprocessing domain and an optional
// extraction function. IsPreprocessing and ExtractPreprocessing both
// consult this table instead of maintaining separate switch statements.
//
// Adding a new preprocessing node for any domain is a single line here
// plus a static extraction function. No switch cases to update in
// multiple places.
// ---------------------------------------------------------------------------

namespace {

std::string JoinedNames(const std::vector<std::string>& names) {
    std::string text;
    for (const auto& name : names) text += (text.empty() ? "" : ", ") + name;
    return text;
}

}  // namespace

// A Text Tokenizer on the path with a Max vocabulary size and no vocabulary
// file can give ids up to that size - 1: an Embedding with fewer rows is
// warned (the real vocabulary, checked when the run starts, may be smaller).
void WarnEmbeddingBelowTokenizerCap(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                                    const std::unordered_set<int>& training_path_ids) {
    const CompiledLayer* embedding = nullptr;
    for (const auto& layer : config.layers) {
        if (layer.type == gui::NodeType::Embedding) {
            embedding = &layer;
            break;
        }
    }
    if (!embedding) return;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::TextTokenizer || !ContainsWhenFiltered(training_path_ids, node.id)) continue;
        const auto file = node.parameters.find("vocab_file");
        if (file != node.parameters.end() && !file->second.empty()) return;
        const long long cap = spatial::ParseIntParam(node.parameters, "max_vocab_size", 10000);
        const long long rows = spatial::ParseIntParam(embedding->parameters, "num_embeddings", 10000);
        if (cap > 0 && rows < cap) {
            AddIssue(config, IssueLevel::Warning,
                     "Embedding '" + embedding->name + "' has " + std::to_string(rows) + " rows (num_embeddings), "
                     "and '" + node.name + "' can give ids up to " + std::to_string(cap - 1) +
                     " (Max vocabulary size " + std::to_string(cap) + "): the run checks the real vocabulary "
                     "when it starts. Set num_embeddings to " + std::to_string(cap) + " to be sure.",
                     embedding->node_id, embedding->name, errors::Compiler::InvalidParameter);
        }
        return;
    }
}

// An image folder's classes against the model's class outputs (TOFIX242
// 2.7c): more classes than outputs, or other than two for a binary loss, is
// refused when the run starts (the one-hot width check; for a binary loss
// ItemRoleTransform, with the same message); said here, on the Data Input.
void CheckImageClassesAgainstOutputs(TrainingConfiguration& config, const gui::MLNode& dataset_node) {
    const auto& names = config.image_split.class_names;
    if (!config.image_split.known || names.empty() || UsesContinuousTargetMetrics(config)) return;
    // Whole classes apart: the outputs are the Train classes (CompileWholeClasses).
    if (config.dataset_roles.policy.whole_classes) return;
    if (UsesScalarBinaryTargets(config.loss_type)) {
        const std::string refusal = BinaryLossClassCountRefusal("'" + dataset_node.name + "'", names);
        if (!refusal.empty())
            AddIssue(config, IssueLevel::Error, refusal, dataset_node.id, dataset_node.name,
                     errors::Data::ClassLabelMismatch);
        return;
    }
    std::string listed;
    for (size_t c = 0; c < names.size() && c < 6; ++c) listed += (c ? ", " : "") + names[c];
    if (names.size() > 6) listed += " ...";
    const std::string classes = std::to_string(names.size()) + " classes (" + listed + ")";
    const size_t outputs = RunClassOutputs(config);
    if (UsesClassIndexTargets(config.loss_type) && outputs > 0 && names.size() > outputs) {
        AddIssue(config, IssueLevel::Error,
                 "'" + dataset_node.name + "' holds " + classes + ", and the model has " + std::to_string(outputs) +
                     " class outputs: set the last layer's units (and the Output's classes) to " +
                     std::to_string(names.size()),
                 dataset_node.id, dataset_node.name, errors::Data::ClassLabelMismatch);
    }
}

// A split that keeps a group column's rows together (TOFIX251 251.11), on the
// Data Split node when the graph has one: refused when the usable rows have
// fewer groups than the parts asked for; a warning when a part's share of the
// rows is more than 5 points from the asked one (whole groups cannot be cut
// finer); the counts, and that the split is not by class. `things`: what a row
// is, "clips" of an audio set, which the counts then start with.
void ReportGroupedSplit(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes, size_t group_count,
                        const std::array<size_t, 3>& rows_in, const std::string& things) {
    const gui::MLNode* split_node = FindNodeById(nodes, config.data_split_node_id);
    const int node_id = split_node ? split_node->id : -1;
    const std::string node_name = split_node ? split_node->name : std::string();
    const std::string quoted = "'" + config.dataset_roles.policy.group_column + "'";
    const std::string values = std::to_string(group_count) + (group_count == 1 ? " value" : " values");
    const auto normalized = split_partition_detail::Normalize(config.train_ratio, config.val_ratio, config.test_ratio);
    const double shares[3] = {normalized.train, normalized.val, normalized.test};
    const size_t asked = static_cast<size_t>(std::count_if(std::begin(shares), std::end(shares), [](double share) { return share > 0.0; }));
    if (group_count < asked) {
        AddIssue(config, IssueLevel::Error,
                 "Keeping " + quoted + " together: " + std::to_string(asked) + " parts need " +
                     std::to_string(asked) + " groups; " + quoted + " has " + values +
                     " among the usable rows. Set a part's ratio to 0, or pick another group column on the Data Input",
                 node_id, node_name, errors::Data::InvalidSplit);
        return;
    }
    const double rows = static_cast<double>(rows_in[0] + rows_in[1] + rows_in[2]);
    bool off = false;
    std::string got, wanted;
    for (size_t p = 0; p < 3; ++p) {
        const double got_percent = 100.0 * static_cast<double>(rows_in[p]) / rows;
        const double wanted_percent = 100.0 * shares[p];
        off = off || (shares[p] > 0.0 && std::abs(got_percent - wanted_percent) > 5.0);
        char text[2][16];
        std::snprintf(text[0], sizeof(text[0]), "%.0f", got_percent);
        std::snprintf(text[1], sizeof(text[1]), "%.0f", wanted_percent);
        got += (p ? " / " : "") + std::string(text[0]);
        wanted += (p ? " / " : "") + std::string(text[1]);
    }
    if (off)
        AddIssue(config, IssueLevel::Warning,
                 "Keeping " + quoted + " together gives " + got + " % of the rows (asked " + wanted + "), with " +
                     values + " kept whole: more values, or other ratios, come closer",
                 node_id, node_name, errors::Data::InvalidSplit);

    char seed[32];
    std::snprintf(seed, sizeof(seed), "%d", config.split_seed);
    AddIssue(config, IssueLevel::Info,
             (things == "clips" ? "Audio: " : "") + CountText(rows_in[0]) + " train · " + CountText(rows_in[1]) + " validation · " + CountText(rows_in[2]) +
                 " test " + things + ", each value of " + quoted + " in one part (" + values +
                 (config.dataset_roles.policy.shuffle ? std::string(", seed ") + seed + ")." : std::string(", in file order).")) +
                 (config.stratified ? " Not by class: Stratified does not apply when a group column keeps rows together."
                                    : ""),
             node_id, node_name);
}

// The same of a table, by the split its run makes. Steps before the Data Split
// change the rows, so theirs are known only when the run starts.
void CompileGroupedTable(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes) {
    const auto& policy = config.dataset_roles.policy;
    if (policy.group_column.empty() || policy.whole_classes || config.training_data_needs_pipeline_run) return;
    const GroupPartCounts counts = CountGroupParts(config);
    if (counts.known) ReportGroupedSplit(config, nodes, counts.groups, counts.rows, "rows");
    // The pins' rows were read by the same split, and have said so.
    if (counts.problem.empty() || std::any_of(config.issues.begin(), config.issues.end(), [&](const ValidationIssue& issue) {
            return issue.level == IssueLevel::Error && issue.message.find(counts.problem) != std::string::npos;
        }))
        return;
    const gui::MLNode* split_node = FindNodeById(nodes, config.data_split_node_id);
    AddIssue(config, IssueLevel::Error, "The split cannot be made: " + counts.problem, split_node ? split_node->id : -1,
             split_node ? split_node->name : std::string(), errors::Data::InvalidSplit);
}

void CompileAudioGroupedSplit(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes) {
    const std::string& column = config.dataset_roles.policy.group_column;
    // Whole classes apart keep a group with its class (CompileWholeClasses).
    if (column.empty() || config.dataset_roles.policy.whole_classes) return;
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    if (!clips || !clips->manifest || clips->manifest->group_column != column) return;
    const AudioManifest& manifest = *clips->manifest;
    const std::vector<int64_t> groups = manifest.Groups();
    std::vector<int64_t> group_of_row;
    for (const size_t row : manifest.UsableRows()) group_of_row.push_back(groups[row]);
    if (group_of_row.empty()) return;
    const auto split = AssignGroupedSplitPartitions(group_of_row, config.train_ratio, config.val_ratio, config.test_ratio,
                                                    config.dataset_roles.policy.shuffle, static_cast<uint32_t>(config.split_seed));
    ReportGroupedSplit(config, nodes, split.group_count, {split.rows[0], split.rows[1], split.rows[2]}, "clips");
}

// The image split's counts and messages (TOFIX178 1.5), on the Data Split
// node when the graph has one.
void CompileImageSplit(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes) {
    const gui::MLNode* split_node = FindNodeById(nodes, config.data_split_node_id);
    const int node_id = split_node ? split_node->id : -1;
    const std::string node_name = split_node ? split_node->name : std::string();
    const bool shuffled = config.dataset_roles.policy.shuffle;
    const bool whole_classes = config.dataset_roles.policy.whole_classes;
    const SampleSplitSettings split{config.train_ratio, config.val_ratio, config.test_ratio, config.stratified,
                                    static_cast<uint32_t>(config.split_seed), shuffled, whole_classes};
    const auto counts = GraphImageSplit(config.dataset_name, split, config.excluded_files);
    if (!counts || !counts->known) return;
    config.image_split = *counts;
    config.image_unreadable_files = counts->unreadable_files;

    // A wired Validation / Test image dataset: read whole, with the training classes.
    for (auto [role, target, what] :
         {std::tuple{&config.dataset_roles.dev, &config.image_split_dev, "Validation"},
          std::tuple{&config.dataset_roles.test, &config.image_split_test, "Test"}}) {
        if (!role->IsSupplied() || !GraphDatasetIsKind(role->dataset_name, GraphDatasetKind::Image)) continue;
        const auto whole = GraphImageSplit(role->dataset_name, SampleSplitSettings{0.0f, 0.0f, 1.0f, false, split.seed}, {});
        if (!whole || !whole->known) continue;
        *target = *whole;
        config.image_unreadable_files.insert(config.image_unreadable_files.end(), whole->unreadable_files.begin(),
                                             whole->unreadable_files.end());
        if (whole->class_names != counts->class_names)
            AddIssue(config, IssueLevel::Error,
                     std::string("The ") + what + " Dataset's classes (" + JoinedNames(whole->class_names) +
                         ") are not the training classes (" + JoinedNames(counts->class_names) +
                         "): the model's outputs would not line up.",
                     node_id, node_name, errors::Data::InvalidSplit);
    }

    const size_t val = config.image_split_dev.known ? config.image_split_dev.parts[2] : counts->parts[1];
    const size_t test = config.image_split_test.known ? config.image_split_test.parts[2] : counts->parts[2];
    auto& manifest = config.dataset_roles.manifest;
    manifest.train_rows = static_cast<int64_t>(counts->parts[0]);
    manifest.dev_rows = static_cast<int64_t>(val);
    manifest.test_rows = static_cast<int64_t>(test);
    if (whole_classes) return;  // CompileWholeClasses gives the counts
    char seed[32];
    std::snprintf(seed, sizeof(seed), "%d", config.split_seed);
    AddIssue(config, IssueLevel::Info,
             "Images: " + CountText(counts->parts[0]) + " train · " + CountText(val) +
                 " validation · " + CountText(test) + " test, " +
                 (shuffled ? std::string(config.stratified ? "by class" : "one shuffle") + " (seed " + seed + ")."
                           : std::string(config.stratified ? "by class, in file order." : "in file order.")),
             node_id, node_name);

    // A class too small for a part's share: that part has none of it. The
    // shares are the ratios over their sum, as the split uses them.
    const auto normalized = split_partition_detail::Normalize(config.train_ratio, config.val_ratio, config.test_ratio);
    const float shares[3] = {normalized.train, normalized.val, normalized.test};
    const char* part_names[3] = {"train", "validation", "test"};
    for (size_t c = 0; c < counts->per_class.size() && c < counts->shown_names.size(); ++c) {
        const auto& by_part = counts->per_class[c];
        const size_t images = by_part[0] + by_part[1] + by_part[2];
        for (size_t part = 1; part < 3; ++part) {
            if (images == 0 || shares[part] <= 0.0f || by_part[part] > 0) continue;
            AddIssue(config, IssueLevel::Warning,
                     "Class '" + counts->shown_names[c] + "' has " + CountText(images) + " image" +
                         (images == 1 ? "" : "s") + ": its " + part_names[part] + " part is empty (" +
                         std::to_string(static_cast<int>(shares[part] * 100.0f + 0.5f)) + " % of " +
                         CountText(images) + " is less than one image). Give it more images or a larger " +
                         (part == 1 ? "Val" : "Test") + " ratio.",
                     node_id, node_name, errors::Data::InvalidSplit);
        }
    }
}

namespace {

using ExtractorFn = void(*)(const gui::MLNode&, TrainingConfiguration&);

struct PreprocessingNodeSpec {
    gui::NodeType type;
    PreprocessingDomain domain;
    ExtractorFn extractor;  // nullptr = recognized but not yet wired
};

// --- Tabular extractors (migrated from the old switch) ---

static void ExtractOneHot(const gui::MLNode& node, TrainingConfiguration& config) {
    config.preprocessing.has_onehot = true;
    if (node.parameters.count("num_classes"))
        config.preprocessing.num_classes = std::stoul(node.parameters.at("num_classes"));
}

// --- Image extractors (Phase 1) ---

static void ExtractImageResize(const gui::MLNode& node, TrainingConfiguration& config) {
    if (!config.image_augmentation.ops.empty() || !config.image_cv_steps.empty()) {
        AddIssue(config, IssueLevel::Error,
                 "Resize must come before the image transforms: the batcher decodes every image at "
                 "the Resize size first",
                 node.id, node.name, errors::Compiler::TensorShapeMismatch);
        return;  // the transforms were checked against the earlier size
    }
    config.image_preprocessing.resize_mode = ResizeMode::Exact;
    if (node.parameters.count("width"))
        config.image_preprocessing.target_width = std::stoi(node.parameters.at("width"));
    if (node.parameters.count("height"))
        config.image_preprocessing.target_height = std::stoi(node.parameters.at("height"));
    if (node.parameters.count("mode")) {
        std::string mode = node.parameters.at("mode");
        if (mode == "exact")       config.image_preprocessing.resize_mode = ResizeMode::Exact;
        else if (mode == "fit")    config.image_preprocessing.resize_mode = ResizeMode::AspectFit;
        else if (mode == "fill")   config.image_preprocessing.resize_mode = ResizeMode::AspectFill;
        else if (mode == "center") config.image_preprocessing.resize_mode = ResizeMode::Center;
    }
    CYXWIZ_BUILDER_INFO("GraphCompiler: Resize {}x{} mode={}",
                 config.image_preprocessing.target_width,
                 config.image_preprocessing.target_height,
                 static_cast<int>(config.image_preprocessing.resize_mode));
}

cyxwiz::image::ImageShape CurrentImageShape(const TrainingConfiguration& config);
std::vector<std::string> CurrentImageChannelNames(const TrainingConfiguration& config);

static void ExtractImageNormalize(const gui::MLNode& node, TrainingConfiguration& config) {
    // What this reads into config.preprocessing reaches every batcher through
    // the run's role transform (BuildRoleTransform, role_transform.h): one
    // mean / std, or one pair per image channel (TOFIX178 1.4) that the image
    // batcher applies on the device after the image steps. "training" values
    // are measured at the run's start and put on the same transform
    // (normalize_from_training.h); audio's per bin / per clip are the audio
    // batcher's own.
    auto& pre = config.preprocessing;
    pre.has_normalization = true;
    pre.norm_node_id = node.id;
    // The pictures of a pin are scaled as those of a set are.
    const PictureSteps* const of_pin = config.loader_pins.PicturesOf(pre.norm_part);
    const PreprocessingDomain domain = of_pin                                          ? PreprocessingDomain::Image
                                       : config.loader_pins.SoundsOf(pre.norm_part) ? PreprocessingDomain::Audio
                                                                                     : config.preprocessing_domain;
    const auto issue = [&](IssueLevel level, const std::string& message) {
        AddIssue(config, level, message, node.id, node.name, errors::Compiler::TensorShapeMismatch);
    };
    std::string error;
    (void)(ParseFloatParam(node.parameters, "mean", 0.0f, pre.norm_mean, error) &&
           ParseFloatParam(node.parameters, "std", 1.0f, pre.norm_std, error));
    if (!error.empty()) return issue(IssueLevel::Error, error);
    const auto it = node.parameters.find("statistics");
    pre.norm_statistics = it == node.parameters.end() || it->second.empty() ? "same" : it->second;
    pre.norm_node_name = node.name;
    if (pre.norm_statistics == "same") {
        // Every value is divided by the std (PyTorch's Normalize refuses a 0 too).
        if (!(pre.norm_std > 0.0f)) {
            char value[32];
            std::snprintf(value, sizeof(value), "%g", pre.norm_std);
            issue(IssueLevel::Error, std::string("Std is ") + value +
                                         ": Normalize divides every value by the std, so it must be greater than 0.");
        }
        return;
    }
    const char* data = domain == PreprocessingDomain::Tabular ? "a table"
                       : domain == PreprocessingDomain::Audio ? "audio"
                       : domain == PreprocessingDomain::Image ? "images"
                       : domain == PreprocessingDomain::Text  ? "text"
                                                                                    : "not audio or images";
    // Audio (TOFIX251 251.7): fitted on the Train clips, or each clip's own;
    // over each clip's real frames (or samples), the padding after them 0.
    // Whether the graph has a feature node is known after the walk: Per bin
    // on the raw waveform, and a Normalize before the feature node, are
    // refused there.
    if (pre.norm_statistics == "per_bin" || pre.norm_statistics == "per_clip") {
        if (domain != PreprocessingDomain::Audio)
            return issue(IssueLevel::Error,
                         std::string(pre.norm_statistics == "per_bin" ? "Per bin" : "Per clip") +
                             " is for audio: this graph's data is " + data + ". Use Same for every channel.");
        return;
    }
    if (pre.norm_statistics != "per_channel" && pre.norm_statistics != "imagenet" && pre.norm_statistics != "training")
        return issue(IssueLevel::Error,
                     "statistics must be same, per_bin, per_clip, per_channel, imagenet or training");
    if (pre.norm_statistics == "training") {
        // Measured at the start of the run on the Train part (TOFIX253 Part B).
        // Audio has its own statistics fitted on the Train clips' real frames
        // (Per bin, TOFIX251).
        if (domain == PreprocessingDomain::Audio)
            return issue(IssueLevel::Error, kNormalizeTrainingNotForAudio);
        pre.norm_mean = 0.0f;
        pre.norm_std = 1.0f;
        const auto per = node.parameters.find("per");
        const std::string per_value = per == node.parameters.end() || per->second.empty() ? "one" : per->second;
        if (per_value != "one" && per_value != "channel" && per_value != "column")
            return issue(IssueLevel::Error, "per must be one, channel or column");
        pre.norm_per_channel = per_value == "channel";
        // Each column (gap 20 of TOFIX270): one pair per feature column of a
        // table, measured with the rest at the run's start.
        pre.norm_per_column = per_value == "column";
        if (pre.norm_per_column) {
            if (domain != PreprocessingDomain::Tabular)
                return issue(IssueLevel::Error,
                             NormalizeEachColumnNeedsTableWords(
                                 domain == PreprocessingDomain::TimeSeries ? "a time series"
                                                                                                : data,
                                 domain == PreprocessingDomain::Image));
            return;
        }
        if (!pre.norm_per_channel) return;
        if (domain != PreprocessingDomain::Image)
            return issue(IssueLevel::Error, std::string("Per: Each channel needs images: this graph's data is ") +
                                                data + ". Choose Per: One value.");
    }
    if (domain != PreprocessingDomain::Image) {
        return issue(IssueLevel::Error, std::string("Per channel needs images: this graph's data is ") + data +
                                            (domain == PreprocessingDomain::Audio
                                                 ? ". Use Per clip or Same for every channel (or Per bin after a "
                                                   "feature node)."
                                                 : ". Use Same for every channel."));
    }
    const size_t channels = (of_pin ? of_pin->Shape() : CurrentImageShape(config)).channels;
    pre.norm_channels = channels;
    pre.norm_channel_names = of_pin ? of_pin->ChannelNames() : CurrentImageChannelNames(config);
    if (pre.norm_statistics == "training") return;  // one per channel, measured at the run's start
    if (pre.norm_statistics == "imagenet") {
        if (channels != 3)
            return issue(IssueLevel::Error, "ImageNet statistics are for RGB images: the images have " +
                                                std::to_string(channels) + " channel" + (channels == 1 ? "" : "s") +
                                                " here" +
                                                (channels > 3 ? " (" + JoinedChannelNames(pre.norm_channel_names) +
                                                                    "). Use Per channel with this data's own "
                                                                    "statistics (Data Studio > Profile > Use in "
                                                                    "Normalize)."
                                                              : std::string(".")));
        pre.norm_channel_mean = cyxwiz::ImageNetChannelMean();
        pre.norm_channel_std = cyxwiz::ImageNetChannelStd();
        issue(IssueLevel::Info, "ImageNet statistics: right for a model pretrained on ImageNet; for training from "
                                "scratch, this data's own (Data Studio > Profile > Use in "
                                "Normalize) centre it better.");
        return;
    }
    std::vector<float> mean, std_dev;
    const auto text = [&](const char* key) {
        const auto found = node.parameters.find(key);
        return found == node.parameters.end() ? std::string() : found->second;
    };
    if (!cyxwiz::ParseChannelValues(text("channel_mean"), mean) || !cyxwiz::ParseChannelValues(text("channel_std"), std_dev))
        return issue(IssueLevel::Error, "Per channel needs a mean and a std for each channel, as numbers "
                                        "(Data Studio > Profile > Use in Normalize fills them)");
    if (mean.size() != channels || std_dev.size() != channels) {
        const size_t given = mean.size() != channels ? mean.size() : std_dev.size();
        const char* what = mean.size() != channels ? " mean" : " std";
        return issue(IssueLevel::Error,
                     std::to_string(given) + what + (given == 1 ? "" : "s") + " for " + std::to_string(channels) +
                         " channel" + (channels == 1 ? "" : "s") + ": the images have " + std::to_string(channels) +
                         " here" +
                         (channels == 1   ? std::string(" (Grayscale or Image Edges before Normalize)")
                          : channels > 3 ? " (" + JoinedChannelNames(pre.norm_channel_names) + ")"
                                         : std::string()) +
                         ". Give one mean and one std per channel (Use in Normalize does).");
    }
    for (size_t c = 0; c < channels; ++c) {
        if (!(std_dev[c] > 0.0f)) {
            char value[32];
            std::snprintf(value, sizeof(value), "%g", std_dev[c]);
            return issue(IssueLevel::Error, "Std " + cyxwiz::ChannelName(c, channels, pre.norm_channel_names) + " is " + value +
                                                ": every std must be greater than 0.");
        }
    }
    pre.norm_channel_mean = std::move(mean);
    pre.norm_channel_std = std::move(std_dev);
}

template <typename T>
bool ParseChoiceParam(const std::map<std::string, std::string>& params, const std::string& key,
                      const std::string& fallback, const std::vector<std::pair<std::string, T>>& choices, T& out,
                      std::string& error) {
    const auto it = params.find(key);
    const std::string value = it == params.end() || it->second.empty() ? fallback : it->second;
    std::string names;
    for (const auto& [name, choice] : choices) {
        if (name == value) {
            out = choice;
            return true;
        }
        names += (names.empty() ? "" : choices.back().first == name ? " or " : ", ") + name;
    }
    error = key + " must be " + names;
    return false;
}

// --- Image transforms (TOFIX140): appended in graph order, run by the image
// batcher on the device after Resize and before Normalize. ---

// The [H, W, C] image the next step receives: the Resize size with three
// channels, after the transforms and OpenCV steps already compiled.
cyxwiz::image::ImageShape CurrentImageShape(const TrainingConfiguration& config) {
    return cyxwiz::CompiledImageShape(config.image_augmentation, config.image_cv_steps, DecodedImageShape(config));
}

// What that image's channels are: "R", "G", "B", "edges".
std::vector<std::string> CurrentImageChannelNames(const TrainingConfiguration& config) {
    return cyxwiz::CompiledImageChannels(config.image_augmentation, config.image_cv_steps, DecodedImageShape(config))
        .names;
}


const std::vector<std::pair<std::string, cyxwiz::image::Interpolation>> kInterpolations = {
    {"nearest", cyxwiz::image::Interpolation::Nearest}, {"bilinear", cyxwiz::image::Interpolation::Bilinear}};

void AppendImageOp(const gui::MLNode& node, const cyxwiz::image::ImageOp& op,
                   const std::string& parse_error, TrainingConfiguration& config) {
    const auto refuse = [&](const std::string& message) {
        AddIssue(config, IssueLevel::Error, message, node.id, node.name,
                 errors::Compiler::TensorShapeMismatch);
    };
    if (!parse_error.empty()) {
        refuse(parse_error);
        return;
    }
    if (config.preprocessing.has_normalization) {
        refuse("Image transforms work on [0, 1] pixels: put this node between Resize and Normalize");
        return;
    }
    const std::string reason = cyxwiz::image::ValidateImageOp(op, CurrentImageShape(config));
    if (!reason.empty()) {
        refuse(reason);
        return;
    }
    config.image_augmentation.ops.push_back(op);
    config.image_op_node_ids.push_back(node.id);
}

// mixup / cutmix mix whole training batches and their one-hot labels; the
// loss check (Cross Entropy) runs with the image checks once the loss is known.
void ExtractImageBatchMix(const gui::MLNode& node, const std::string& method, TrainingConfiguration& config) {
    const auto refuse = [&](const std::string& message) {
        AddIssue(config, IssueLevel::Error, message, node.id, node.name, errors::Compiler::TensorShapeMismatch);
    };
    float alpha = 1.0f, probability = 0.5f;
    std::string error;
    if (ParseFloatParam(node.parameters, "alpha", 1.0f, alpha, error)) {
        ParseFloatParam(node.parameters, "probability", 0.5f, probability, error);
    }
    if (!error.empty()) return refuse(error);
    if (config.preprocessing.has_normalization) {
        return refuse("Image transforms work on [0, 1] pixels: put this node between Resize and Normalize");
    }
    if (!(alpha > 0.0f)) return refuse("alpha must be greater than 0");
    if (!(probability >= 0.0f && probability <= 1.0f)) return refuse("probability must be between 0 and 1");
    if (config.image_augmentation.mix != cyxwiz::image::BatchMix::None) {
        return refuse("Only one mixup or cutmix per graph: each training batch is mixed once");
    }
    config.image_augmentation.mix =
        method == "mixup" ? cyxwiz::image::BatchMix::MixUp : cyxwiz::image::BatchMix::CutMix;
    config.image_augmentation.mix_alpha = alpha;
    config.image_augmentation.mix_probability = probability;
    config.image_mix_node_id = node.id;
}

// Quality Analyzer: a dataset filter. The image checks below judge its cached
// analysis once the dataset and the Resize size are known.
void ExtractImageQuality(const gui::MLNode& node, TrainingConfiguration& config) {
    const auto refuse = [&](const std::string& message) {
        AddIssue(config, IssueLevel::Error, message, node.id, node.name, errors::Compiler::TensorShapeMismatch);
    };
    if (config.image_quality_node_id >= 0) {
        return refuse("Only one Quality Analyzer per graph");
    }
    config.image_quality_node_id = node.id;
}

// Augmentation Preset: the recipe's ops, appended as if the nodes were wired.
void ExtractAugmentationPreset(const gui::MLNode& node, TrainingConfiguration& config) {
    using cyxwiz::image::ImageOp;
    using cyxwiz::image::ImageOpKind;
    const auto it = node.parameters.find("preset");
    const std::string preset = it == node.parameters.end() ? "cifar" : it->second;
    ImageOp flip;
    flip.kind = ImageOpKind::HorizontalFlip;
    flip.probability = 0.5f;
    std::vector<ImageOp> ops;
    if (preset == "flip") {
        ops = {flip};
    } else if (preset == "cifar" || preset == "cifar_cutout") {
        const auto shape = CurrentImageShape(config);
        ImageOp crop;
        crop.kind = ImageOpKind::RandomCrop;
        crop.height = static_cast<int>(shape.height);
        crop.width = static_cast<int>(shape.width);
        crop.padding = 4;
        ops = {crop, flip};
        if (preset == "cifar_cutout") {
            ImageOp cutout;
            cutout.kind = ImageOpKind::Erase;
            cutout.erase_method = cyxwiz::image::EraseMethod::Cutout;
            cutout.cutout_size = 16;
            cutout.probability = 1.0f;
            ops.push_back(cutout);
        }
    } else if (preset == "randaugment") {
        ImageOp rand;
        rand.kind = ImageOpKind::RandAugment;
        rand.num_ops = 2;
        rand.magnitude = 9;
        rand.probability = 1.0f;
        ops = {flip, rand};
    } else {
        AppendImageOp(node, flip, "preset must be flip, cifar, cifar_cutout or randaugment", config);
        return;
    }
    for (const auto& op : ops) {
        const size_t before = config.issues.size();
        AppendImageOp(node, op, "", config);
        if (config.issues.size() != before) return;  // the first refusal names the problem
    }
}

static void ExtractImageTransform(const gui::MLNode& node, TrainingConfiguration& config) {
    using cyxwiz::image::ImageOpKind;
    if (node.type == gui::NodeType::AugmentationPreset) {
        ExtractAugmentationPreset(node, config);
        return;
    }
    cyxwiz::image::ImageOp op;
    std::string error;
    const auto& p = node.parameters;
    switch (node.type) {
        case gui::NodeType::CenterCrop:
        case gui::NodeType::RandomCrop:
            op.kind = node.type == gui::NodeType::CenterCrop ? ImageOpKind::CenterCrop : ImageOpKind::RandomCrop;
            if (ParseIntParam(p, "width", 224, op.width, error) && ParseIntParam(p, "height", 224, op.height, error) &&
                node.type == gui::NodeType::RandomCrop) {
                ParseIntParam(p, "padding", 0, op.padding, error);
            }
            break;
        case gui::NodeType::HorizontalFlip:
        case gui::NodeType::VerticalFlip:
            op.kind = node.type == gui::NodeType::HorizontalFlip ? ImageOpKind::HorizontalFlip
                                                                 : ImageOpKind::VerticalFlip;
            ParseFloatParam(p, "probability", 0.5f, op.probability, error);
            break;
        case gui::NodeType::ImageRotate:
            op.kind = ImageOpKind::Rotate;
            if (ParseFloatParam(p, "max_angle", 15.0f, op.max_angle, error) &&
                ParseFloatParam(p, "probability", 0.5f, op.probability, error)) {
                ParseChoiceParam(p, "interpolation", "nearest", kInterpolations, op.interpolation, error);
            }
            break;
        case gui::NodeType::RandomResizedCrop: {
            // 0 keeps the size of the image coming in.
            op.kind = ImageOpKind::RandomResizedCrop;
            const auto incoming = CurrentImageShape(config);
            if (ParseIntParam(p, "width", 0, op.width, error) && ParseIntParam(p, "height", 0, op.height, error) &&
                ParseFloatParam(p, "scale_min", 0.08f, op.scale_min, error) &&
                ParseFloatParam(p, "scale_max", 1.0f, op.scale_max, error) &&
                ParseFloatParam(p, "ratio_min", 0.75f, op.ratio_min, error) &&
                ParseFloatParam(p, "ratio_max", 1.3333f, op.ratio_max, error)) {
                ParseChoiceParam(p, "interpolation", "bilinear", kInterpolations, op.interpolation, error);
            }
            if (op.width == 0) op.width = static_cast<int>(incoming.width);
            if (op.height == 0) op.height = static_cast<int>(incoming.height);
            break;
        }
        case gui::NodeType::RandomAffine:
            op.kind = ImageOpKind::RandomAffine;
            if (ParseFloatParam(p, "degrees", 10.0f, op.max_angle, error) &&
                ParseFloatParam(p, "translate_x", 0.1f, op.translate_x, error) &&
                ParseFloatParam(p, "translate_y", 0.1f, op.translate_y, error) &&
                ParseFloatParam(p, "scale_min", 0.9f, op.zoom_min, error) &&
                ParseFloatParam(p, "scale_max", 1.1f, op.zoom_max, error) &&
                ParseFloatParam(p, "shear_x_min", 0.0f, op.shear_x_min, error) &&
                ParseFloatParam(p, "shear_x_max", 0.0f, op.shear_x_max, error) &&
                ParseFloatParam(p, "shear_y_min", 0.0f, op.shear_y_min, error) &&
                ParseFloatParam(p, "shear_y_max", 0.0f, op.shear_y_max, error) &&
                ParseFloatParam(p, "fill", 0.0f, op.fill, error)) {
                ParseChoiceParam(p, "interpolation", "nearest", kInterpolations, op.interpolation, error);
            }
            break;
        case gui::NodeType::RandomPerspective:
            op.kind = ImageOpKind::RandomPerspective;
            if (ParseFloatParam(p, "distortion", 0.5f, op.distortion, error) &&
                ParseFloatParam(p, "probability", 0.5f, op.probability, error) &&
                ParseFloatParam(p, "fill", 0.0f, op.fill, error)) {
                ParseChoiceParam(p, "interpolation", "bilinear", kInterpolations, op.interpolation, error);
            }
            break;
        case gui::NodeType::GaussianNoise:
            op.kind = ImageOpKind::GaussianNoise;
            if (ParseFloatParam(p, "mean", 0.0f, op.noise_mean, error)) ParseFloatParam(p, "sigma", 0.1f, op.sigma, error);
            op.clip = ParseBoolParam(p, "clip", true);
            break;
        case gui::NodeType::RandomGrayscale:
            op.kind = ImageOpKind::RandomGrayscale;
            ParseFloatParam(p, "probability", 0.1f, op.probability, error);
            break;
        case gui::NodeType::ColorJitter:
            op.kind = ImageOpKind::ColorJitter;
            if (ParseFloatParam(p, "brightness", 0.2f, op.brightness, error) &&
                ParseFloatParam(p, "contrast", 0.2f, op.contrast, error) &&
                ParseFloatParam(p, "saturation", 0.2f, op.saturation, error)) {
                ParseFloatParam(p, "hue", 0.1f, op.hue, error);
            }
            break;
        case gui::NodeType::ImageGaussianBlur:
            op.kind = ImageOpKind::GaussianBlur;
            if (ParseIntParam(p, "kernel_size", 5, op.kernel_size, error)) {
                ParseFloatParam(p, "sigma", 1.0f, op.sigma, error);
            }
            break;
        case gui::NodeType::Grayscale:
            op.kind = ImageOpKind::Grayscale;
            break;
        case gui::NodeType::MorphologyTransform: {
            op.kind = ImageOpKind::Morphology;
            op.kernel_size = 3;
            using cyxwiz::image::MorphologyOp;
            static const std::map<std::string, MorphologyOp> operations = {
                {"erode", MorphologyOp::Erode},       {"dilate", MorphologyOp::Dilate},
                {"open", MorphologyOp::Open},         {"close", MorphologyOp::Close},
                {"gradient", MorphologyOp::Gradient}, {"tophat", MorphologyOp::TopHat},
                {"blackhat", MorphologyOp::BlackHat},
            };
            const auto it = p.find("operation");
            const std::string operation = it == p.end() ? "open" : it->second;
            if (const auto found = operations.find(operation); found != operations.end()) {
                op.morphology = found->second;
            } else if (operation == "blur") {
                error = "Morphology operation 'blur' is retired; use Image Gaussian Blur";
            } else {
                error = "operation must be erode, dilate, open, close, gradient, tophat or blackhat";
            }
            if (error.empty()) ParseIntParam(p, "kernel_size", 3, op.kernel_size, error);
            break;
        }
        case gui::NodeType::AdvancedAugment: {
            op.kind = ImageOpKind::Erase;
            const auto it = p.find("method");
            const std::string method = it == p.end() ? "cutout" : it->second;
            if (method == "mixup" || method == "cutmix") {
                ExtractImageBatchMix(node, method, config);
                return;
            }
            if (method == "randaugment") {
                op.kind = ImageOpKind::RandAugment;
                if (ParseFloatParam(p, "probability", 0.5f, op.probability, error) &&
                    ParseIntParam(p, "num_ops", 2, op.num_ops, error)) {
                    ParseIntParam(p, "magnitude", 9, op.magnitude, error);
                }
                break;
            }
            if (method == "autoaugment") {
                op.kind = ImageOpKind::AutoAugment;
                if (ParseFloatParam(p, "probability", 0.5f, op.probability, error)) {
                    using cyxwiz::image::AutoAugmentPolicy;
                    ParseChoiceParam<AutoAugmentPolicy>(p, "policy", "imagenet",
                                                        {{"imagenet", AutoAugmentPolicy::ImageNet},
                                                         {"cifar10", AutoAugmentPolicy::Cifar10},
                                                         {"svhn", AutoAugmentPolicy::Svhn}},
                                                        op.policy, error);
                }
                break;
            }
            if (method == "trivialaugment") {
                op.kind = ImageOpKind::TrivialAugment;
                if (ParseFloatParam(p, "probability", 0.5f, op.probability, error)) {
                    ParseIntParam(p, "magnitude_bins", 31, op.magnitude_bins, error);
                }
                break;
            }
            if (method == "augmix") {
                // torchvision AugMix samples its chains with bilinear interpolation.
                op.kind = ImageOpKind::AugMix;
                op.interpolation = cyxwiz::image::Interpolation::Bilinear;
                if (ParseFloatParam(p, "probability", 0.5f, op.probability, error) &&
                    ParseIntParam(p, "severity", 3, op.severity, error) &&
                    ParseIntParam(p, "mixture_width", 3, op.mixture_width, error) &&
                    ParseIntParam(p, "chain_depth", -1, op.chain_depth, error)) {
                    ParseFloatParam(p, "alpha", 1.0f, op.alpha, error);
                }
                break;
            }
            if (method == "cutout") {
                op.erase_method = cyxwiz::image::EraseMethod::Cutout;
            } else if (method == "random_erasing") {
                op.erase_method = cyxwiz::image::EraseMethod::RandomErasing;
            } else {
                error = "method must be cutout, random_erasing, mixup, cutmix, randaugment, autoaugment, "
                        "trivialaugment or augmix";
            }
            if (error.empty() && ParseFloatParam(p, "probability", 0.5f, op.probability, error) &&
                ParseIntParam(p, "cutout_size", 16, op.cutout_size, error) &&
                ParseFloatParam(p, "scale_min", 0.02f, op.scale_min, error) &&
                ParseFloatParam(p, "scale_max", 0.33f, op.scale_max, error) &&
                ParseFloatParam(p, "ratio_min", 0.3f, op.ratio_min, error) &&
                ParseFloatParam(p, "ratio_max", 3.3f, op.ratio_max, error)) {
                ParseFloatParam(p, "value", 0.0f, op.value, error);
            }
            break;
        }
        default:
            return;
    }
    AppendImageOp(node, op, error, config);
}

// --- OpenCV image steps (TOFIX178 1.3f): done once when the images are
// prepared, in canvas order with the device transforms done once. ---

// "0,0, 1,0, 1,1, 0,1": x and y of each point, as fractions of the image.
bool ParsePointsParam(const std::map<std::string, std::string>& params, const std::string& key, int count,
                      std::array<float, 8>& out, std::string& error) {
    const auto it = params.find(key);
    if (it == params.end() || it->second.empty()) return true;
    std::string text = it->second;
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream in(text);
    std::vector<float> values;
    for (float v; in >> v;) values.push_back(v);
    if (!in.eof() || values.size() != static_cast<size_t>(2 * count)) {
        error = key + " must be " + std::to_string(2 * count) + " numbers: x, y of each of the " +
                std::to_string(count) + " points";
        return false;
    }
    for (size_t i = 0; i < values.size(); ++i) out[i] = values[i];
    return true;
}

static void ExtractImageCvStep(const gui::MLNode& node, TrainingConfiguration& config) {
    using cyxwiz::CvImageStepKind;
    cyxwiz::CvImageStep s;
    s.node_id = node.id;
    s.node_name = node.name;
    s.position = config.image_augmentation.ops.size();
    std::string error;
    const auto& p = node.parameters;
    switch (node.type) {
        case gui::NodeType::ImageContrast:
            s.kind = CvImageStepKind::Contrast;
            (void)(ParseFloatParam(p, "clip_limit", 2.0f, s.clip_limit, error) &&
                ParseIntParam(p, "tile_grid", 8, s.tile_grid, error) &&
                ParseChoiceParam<cyxwiz::CvContrastColour>(
                    p, "colour", "lightness",
                    {{"lightness", cyxwiz::CvContrastColour::Lightness},
                     {"each_channel", cyxwiz::CvContrastColour::EachChannel}},
                    s.colour, error));
            break;
        case gui::NodeType::ImageDenoise:
            s.kind = CvImageStepKind::Denoise;
            (void)(ParseFloatParam(p, "strength", 10.0f, s.strength, error) &&
                ParseFloatParam(p, "colour_strength", 10.0f, s.colour_strength, error) &&
                ParseIntParam(p, "patch_size", 7, s.patch_size, error) &&
                ParseIntParam(p, "search_size", 21, s.search_size, error));
            break;
        case gui::NodeType::ImageSharpen:
            s.kind = CvImageStepKind::Sharpen;
            (void)(ParseFloatParam(p, "amount", 1.0f, s.amount, error) && ParseFloatParam(p, "radius", 1.0f, s.radius, error) &&
                ParseFloatParam(p, "threshold", 0.0f, s.threshold, error));
            break;
        case gui::NodeType::ImageEdges:
            s.kind = CvImageStepKind::Edges;
            (void)(ParseChoiceParam<cyxwiz::CvEdgeMethod>(p, "method", "canny",
                                                   {{"canny", cyxwiz::CvEdgeMethod::Canny},
                                                    {"sobel", cyxwiz::CvEdgeMethod::Sobel},
                                                    {"laplacian", cyxwiz::CvEdgeMethod::Laplacian},
                                                    {"scharr", cyxwiz::CvEdgeMethod::Scharr},
                                                    {"log", cyxwiz::CvEdgeMethod::LoG},
                                                    {"dog", cyxwiz::CvEdgeMethod::DoG},
                                                    {"custom", cyxwiz::CvEdgeMethod::Custom}},
                                                   s.edge_method, error) &&
                ParseChoiceParam<cyxwiz::CvEdgeDirection>(p, "direction", "magnitude",
                                                   {{"magnitude", cyxwiz::CvEdgeDirection::Magnitude},
                                                    {"x", cyxwiz::CvEdgeDirection::X},
                                                    {"y", cyxwiz::CvEdgeDirection::Y},
                                                    {"angle", cyxwiz::CvEdgeDirection::Angle}},
                                                   s.edge_direction, error) &&
                ParseFloatParam(p, "sigma", 1.0f, s.edge_sigma, error) &&
                ParseFloatParam(p, "sigma2", 1.6f, s.edge_sigma2, error) &&
                ParseFloatParam(p, "threshold1", 50.0f, s.threshold1, error) &&
                ParseFloatParam(p, "threshold2", 150.0f, s.threshold2, error) &&
                ParseIntParam(p, "kernel_size", 3, s.edge_kernel, error) &&
                ParseChoiceParam<bool>(p, "custom_use", "pair", {{"pair", true}, {"single", false}},
                                       s.edge_custom_pair, error));
            if (const auto typed = p.find("custom_kernel"); typed != p.end()) s.edge_custom_kernel = typed->second;
            s.edge_keep_image = ParseBoolParam(p, "keep_image", false);
            break;
        case gui::NodeType::ImageSmooth:
            s.kind = CvImageStepKind::Smooth;
            (void)(ParseChoiceParam<cyxwiz::CvSmoothMethod>(p, "method", "median",
                                                     {{"box", cyxwiz::CvSmoothMethod::Box},
                                                      {"median", cyxwiz::CvSmoothMethod::Median},
                                                      {"bilateral", cyxwiz::CvSmoothMethod::Bilateral}},
                                                     s.smooth_method, error) &&
                ParseIntParam(p, "kernel_size", 5, s.kernel_size, error) &&
                ParseFloatParam(p, "sigma_color", 75.0f, s.sigma_color, error) &&
                ParseFloatParam(p, "sigma_space", 75.0f, s.sigma_space, error));
            break;
        case gui::NodeType::ImageWarp: {
            s.kind = CvImageStepKind::Warp;
            const int count = ParseChoiceParam<cyxwiz::CvWarpMethod>(
                                  p, "method", "four_corners",
                                  {{"four_corners", cyxwiz::CvWarpMethod::FourCorners},
                                   {"three_points", cyxwiz::CvWarpMethod::ThreePoints},
                                   {"log_polar", cyxwiz::CvWarpMethod::LogPolar},
                                   {"linear_polar", cyxwiz::CvWarpMethod::LinearPolar}},
                                  s.warp_method, error)
                                  ? (s.warp_method == cyxwiz::CvWarpMethod::ThreePoints ? 3 : 4)
                                  : 0;
            if (count == 3) s.source_points[6] = s.source_points[7] = s.target_points[6] = s.target_points[7] = 0.0f;
            const bool polar = s.warp_method == cyxwiz::CvWarpMethod::LogPolar ||
                               s.warp_method == cyxwiz::CvWarpMethod::LinearPolar;
            if (count > 0 && !polar) {
                (void)(ParsePointsParam(p, "source_points", count, s.source_points, error) &&
                    ParsePointsParam(p, "target_points", count, s.target_points, error));
            }
            if (error.empty()) {
                (void)(ParseChoiceParam<cyxwiz::CvWarpInterpolation>(
                    p, "interpolation", "linear",
                    {{"nearest", cyxwiz::CvWarpInterpolation::Nearest},
                     {"linear", cyxwiz::CvWarpInterpolation::Linear},
                     {"cubic", cyxwiz::CvWarpInterpolation::Cubic},
                     {"lanczos", cyxwiz::CvWarpInterpolation::Lanczos}},
                    s.interpolation, error) &&
                    ParseFloatParam(p, "center_x", 0.5f, s.center_x, error) &&
                    ParseFloatParam(p, "center_y", 0.5f, s.center_y, error) &&
                    ParseFloatParam(p, "max_radius", 0.5f, s.max_radius, error) &&
                    ParseIntParam(p, "width", 0, s.out_width, error) &&
                    ParseIntParam(p, "height", 0, s.out_height, error));
                s.inverse = ParseBoolParam(p, "inverse");
            }
            break;
        }
        case gui::NodeType::ImagePyramid:
            s.kind = CvImageStepKind::Pyramid;
            (void)(ParseChoiceParam<cyxwiz::CvPyramidOperation>(p, "operation", "down",
                                                         {{"down", cyxwiz::CvPyramidOperation::Down},
                                                          {"up", cyxwiz::CvPyramidOperation::Up},
                                                          {"detail", cyxwiz::CvPyramidOperation::Detail}},
                                                         s.pyramid, error) &&
                ParseIntParam(p, "levels", 1, s.levels, error));
            break;
        case gui::NodeType::ImageFilter: {
            using cyxwiz::CvFilterPreset;
            using cyxwiz::CvFilterDirection;
            s.kind = CvImageStepKind::Filter;
            (void)(ParseChoiceParam<CvFilterPreset>(
                       p, "preset", "sharpen",
                       {{"custom", CvFilterPreset::Custom},        {"identity", CvFilterPreset::Identity},
                        {"box", CvFilterPreset::Box},              {"sharpen", CvFilterPreset::Sharpen},
                        {"emboss", CvFilterPreset::Emboss},        {"outline", CvFilterPreset::Outline},
                        {"prewitt_x", CvFilterPreset::PrewittX},   {"prewitt_y", CvFilterPreset::PrewittY},
                        {"roberts_x", CvFilterPreset::RobertsX},   {"roberts_y", CvFilterPreset::RobertsY},
                        {"kirsch", CvFilterPreset::Kirsch},        {"robinson", CvFilterPreset::Robinson}},
                       s.filter_preset, error) &&
                   ParseChoiceParam<CvFilterDirection>(
                       p, "direction", "n",
                       {{"n", CvFilterDirection::N}, {"ne", CvFilterDirection::NE}, {"e", CvFilterDirection::E},
                        {"se", CvFilterDirection::SE}, {"s", CvFilterDirection::S}, {"sw", CvFilterDirection::SW},
                        {"w", CvFilterDirection::W}, {"nw", CvFilterDirection::NW}},
                       s.filter_direction, error) &&
                   ParseChoiceParam<cyxwiz::CvFilterBorder>(
                       p, "border", "reflect_101",
                       {{"reflect_101", cyxwiz::CvFilterBorder::Reflect101},
                        {"reflect", cyxwiz::CvFilterBorder::Reflect},
                        {"replicate", cyxwiz::CvFilterBorder::Replicate},
                        {"zero", cyxwiz::CvFilterBorder::Zero}},
                       s.filter_border, error) &&
                   ParseChoiceParam<cyxwiz::CvFilterOutput>(
                       p, "output", "clip",
                       {{"clip", cyxwiz::CvFilterOutput::Clip},
                        {"absolute", cyxwiz::CvFilterOutput::Absolute},
                        {"offset", cyxwiz::CvFilterOutput::Offset}},
                       s.filter_output, error));
            if (const auto typed = p.find("kernel"); typed != p.end()) s.filter_kernel = typed->second;
            s.filter_normalize = ParseBoolParam(p, "normalize", false);
            break;
        }
        case gui::NodeType::ImageGabor:
            s.kind = CvImageStepKind::Gabor;
            (void)(ParseIntParam(p, "orientations", 4, s.gabor_orientations, error) &&
                   ParseFloatParam(p, "bandwidth", 1.0f, s.gabor_bandwidth, error) &&
                   ParseFloatParam(p, "aspect", 0.5f, s.gabor_aspect, error) &&
                   ParseChoiceParam<cyxwiz::CvGaborResponse>(p, "response", "energy",
                                                            {{"energy", cyxwiz::CvGaborResponse::Energy},
                                                             {"even", cyxwiz::CvGaborResponse::Even},
                                                             {"odd", cyxwiz::CvGaborResponse::Odd}},
                                                            s.gabor_response, error));
            if (const auto typed = p.find("wavelengths"); typed != p.end()) s.gabor_wavelengths = typed->second;
            s.gabor_keep_image = ParseBoolParam(p, "keep_image", false);
            break;
        default:
            return;
    }
    const auto issue = [&](IssueLevel level, const std::string& message) {
        AddIssue(config, level, message, node.id, node.name, errors::Compiler::TensorShapeMismatch);
    };
    if (!error.empty()) return issue(IssueLevel::Error, error);
    if (config.preprocessing.has_normalization)
        return issue(IssueLevel::Error,
                     "Image steps work on [0, 1] pixels: put this node between Resize and Normalize");
    for (const auto& op : config.image_augmentation.ops) {
        if (cyxwiz::image::IsRandomImageOp(op.kind))
            return issue(IssueLevel::Error, "Runs once on the prepared images, so it must come before the first "
                                            "random step: move it before " + cyxwiz::ImageOpText(op));
    }
    const auto shape = CurrentImageShape(config);
    if (const std::string why = cyxwiz::ValidateCvImageStep(s, shape); !why.empty())
        return issue(IssueLevel::Error, why);
    const auto after = cyxwiz::CvImageShapeAfter(s, shape);
    if (s.kind == CvImageStepKind::Denoise) {
        // Measured on this PC's cats vs dogs at 64 x 64 x 3, patch 7, search 21
        // (TOFIX178 1.3f): 44.5 ms an image on one core; it grows with the area
        // and the search window.
        const double ms = 44.5 * static_cast<double>(shape.height * shape.width) / (64.0 * 64.0) *
                          (static_cast<double>(s.search_size) * s.search_size) / (21.0 * 21.0) *
                          (shape.channels == 3 ? 1.0 : 0.5 * static_cast<double>(shape.channels));
        const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
        char text[256];
        std::snprintf(text, sizeof(text),
                      "About %.0f ms an image at %zu × %zu: preparing 10,000 images takes about %.0f s on "
                      "%u cores, once. Later runs read the prepared images.",
                      ms, shape.width, shape.height, ms * 10000.0 / 1000.0 / cores, cores);
        issue(IssueLevel::Warning, text);
    }
    if (s.kind == CvImageStepKind::Edges && s.edge_keep_image) {
        auto names = CurrentImageChannelNames(config);
        names.push_back("edges");
        issue(IssueLevel::Info, "Adds one channel: the images become " + std::to_string(after.width) + " × " +
                                    std::to_string(after.height) + " × " + std::to_string(after.channels) +
                                    " here (" + JoinedChannelNames(names) +
                                    "). Colour transforms and ImageNet statistics need RGB: put them before, "
                                    "and give Normalize one mean and std per channel");
    } else if (s.kind == CvImageStepKind::Edges && shape.channels > 1) {
        issue(IssueLevel::Info, "Gives one channel: the images become " + std::to_string(after.width) +
                                    " × " + std::to_string(after.height) + " × 1 here");
    }
    if (s.kind == CvImageStepKind::Gabor) {
        auto names = s.gabor_keep_image ? CurrentImageChannelNames(config) : std::vector<std::string>();
        for (auto& name : cyxwiz::GaborChannelNames(s)) names.push_back(std::move(name));
        issue(IssueLevel::Info, "One channel per filter: the images become " + std::to_string(after.width) + " × " +
                                    std::to_string(after.height) + " × " + std::to_string(after.channels) +
                                    " here (" + JoinedChannelNames(names) +
                                    "). Colour transforms and ImageNet statistics need RGB: put them before, "
                                    "and give Normalize one mean and std per channel");
    }
    if (s.kind == CvImageStepKind::Filter && s.filter_output == cyxwiz::CvFilterOutput::Clip) {
        cyxwiz::FilterKernel kernel;
        if (cyxwiz::ResolveFilterKernel(s, kernel) && std::fabs(kernel.Sum()) < 1e-6f)
            issue(IssueLevel::Info, "This kernel sums to 0: flat areas become black and negative responses are cut. "
                                    "Output absolute keeps both signs' size; offset stores them around mid-grey");
    }
    config.image_cv_steps.push_back(std::move(s));
}

// --- Audio extractors (Phase 2.1) ---
//
// The feature node's parameters (has_feature_node), the Voice Activity node's
// (voice_activity), the Even Out the Level node's (level) and the Audio
// Augmentation node's (has_augmentation, augmentation) go into config.audio_preprocessing.
// AudioDatasetBatcher makes the features from this alone; without a feature
// node the compiler reports CW-C-0205 and the batcher refuses.

static void ExtractAudioFeature(const gui::MLNode& node, TrainingConfiguration& config) {
    if (const std::string error = ReadAudioFeatureNode(node, config.audio_preprocessing); !error.empty())
        AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + error, node.id, node.name,
                 errors::Compiler::InvalidParameter);
}

static void ExtractVoiceActivity(const gui::MLNode& node, TrainingConfiguration& config) {
    if (const std::string error = ReadVoiceActivityNode(node, config.audio_preprocessing); !error.empty())
        AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + error, node.id, node.name,
                 errors::Compiler::InvalidParameter);
}

static void ExtractEvenLevel(const gui::MLNode& node, TrainingConfiguration& config) {
    if (const std::string error = ReadEvenLevelNode(node, config.audio_preprocessing); !error.empty())
        AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + error, node.id, node.name,
                 errors::Compiler::InvalidParameter);
}

static void ExtractAudioAugmentation(const gui::MLNode& node, TrainingConfiguration& config) {
    if (const std::string error = ReadAudioAugmentationNode(node, config.audio_preprocessing); !error.empty())
        AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + error, node.id, node.name,
                 errors::Compiler::InvalidParameter);
    CYXWIZ_BUILDER_INFO("GraphCompiler: AudioAugmentation {}",
                        AudioAugmentationSummary(config.audio_preprocessing.augmentation));
}

// --- Text preprocessing ---
// TextTokenizer is applied by the pipeline run before training. The compiler
// still extracts its shape contract so recurrent preflight uses the graph's
// current max_length.
static void ExtractTextTokenizerShape(
    const gui::MLNode& node,
    TrainingConfiguration& config) {
    try {
        config.text_preprocessing.max_length = TextTokenizerLength(node);
    } catch (const std::invalid_argument& error) {
        AddIssue(config, IssueLevel::Error, error.what(), node.id, node.name, errors::Compiler::InvalidParameter);
        return;
    }
    // The token table (output_mode wide) is padded at the end with pad_value:
    // its rows' real tokens are counted from it.
    const auto mode = node.parameters.find("output_mode");
    if (mode == node.parameters.end() || mode->second.empty() || mode->second == "wide") {
        config.token_padding = TokenPadding{
            static_cast<int64_t>(ParseSizeParam(node.parameters, "pad_value", 0))};
    }
    CYXWIZ_BUILDER_INFO("GraphCompiler: TextTokenizer max_length={} drives text input shape",
                 config.text_preprocessing.max_length);
}

static void ExtractTextVectorizerShape(
    const gui::MLNode& node,
    TrainingConfiguration& config) {
    const int max_features = static_cast<int>(
        ParseSizeParam(node.parameters, "max_features", 2000));
    config.text_preprocessing.max_length = std::max(1, max_features);
    CYXWIZ_BUILDER_INFO(
        "GraphCompiler: text vectorizer max_features={} drives text input shape",
        config.text_preprocessing.max_length);
}


// --- TimeSeries extractors (Phase 4 — deferred) ---

// --- The table ---

static const PreprocessingNodeSpec kPreprocessingSpecs[] = {
    // Normalize works on every batcher (its role transform), tabular, image or audio.
    // Tabular (existing, migrated from switch)
    {gui::NodeType::Normalize,          PreprocessingDomain::General,     ExtractImageNormalize},
    {gui::NodeType::OneHotEncode,       PreprocessingDomain::Tabular,     ExtractOneHot},
    {gui::NodeType::StandardScaler,     PreprocessingDomain::General,     nullptr},
    {gui::NodeType::LogTransform,       PreprocessingDomain::General,     nullptr},
    // General (domain-agnostic data pipeline nodes — no extraction needed)
    {gui::NodeType::DataSplit,          PreprocessingDomain::General,     nullptr},
    {gui::NodeType::DataLoader,         PreprocessingDomain::General,     nullptr},
    // Metric learning: compiled by ExtractMetricSamplingConfiguration
    {gui::NodeType::PairDatasetBuilder,    PreprocessingDomain::General,  nullptr},
    {gui::NodeType::TripletDatasetBuilder, PreprocessingDomain::General,  nullptr},
    // Image (Phase 1)
    {gui::NodeType::Resize,             PreprocessingDomain::Image,       ExtractImageResize},
    {gui::NodeType::CenterCrop,         PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::RandomCrop,         PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::HorizontalFlip,     PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::VerticalFlip,       PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::ImageRotate,        PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::ColorJitter,        PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::ImageGaussianBlur,  PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::Grayscale,          PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::MorphologyTransform, PreprocessingDomain::Image,      ExtractImageTransform},
    {gui::NodeType::AdvancedAugment,    PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::AugmentationPreset, PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::QualityAnalyzer,    PreprocessingDomain::Image,       ExtractImageQuality},
    // OpenCV steps done once with the images (TOFIX178 1.3f)
    {gui::NodeType::ImageContrast,      PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageDenoise,       PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageSharpen,       PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageEdges,         PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageSmooth,        PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageWarp,          PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImagePyramid,       PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageFilter,        PreprocessingDomain::Image,       ExtractImageCvStep},
    {gui::NodeType::ImageGabor,         PreprocessingDomain::Image,       ExtractImageCvStep},
    // Augmentation steps drawn per batch (TOFIX178 1.6b)
    {gui::NodeType::RandomResizedCrop,  PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::RandomAffine,       PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::RandomPerspective,  PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::GaussianNoise,      PreprocessingDomain::Image,       ExtractImageTransform},
    {gui::NodeType::RandomGrayscale,    PreprocessingDomain::Image,       ExtractImageTransform},
    // Audio (Phase 2.1)
    {gui::NodeType::Spectrogram,        PreprocessingDomain::Audio,       ExtractAudioFeature},
    {gui::NodeType::MelSpectrogram,     PreprocessingDomain::Audio,       ExtractAudioFeature},
    {gui::NodeType::MFCC,               PreprocessingDomain::Audio,       ExtractAudioFeature},
    {gui::NodeType::KaldiFilterbank,    PreprocessingDomain::Audio,       ExtractAudioFeature},
    {gui::NodeType::Chroma,             PreprocessingDomain::Audio,       ExtractAudioFeature},
    {gui::NodeType::VoiceActivity,      PreprocessingDomain::Audio,       ExtractVoiceActivity},
    {gui::NodeType::EvenLevel,          PreprocessingDomain::Audio,       ExtractEvenLevel},
    {gui::NodeType::AudioAugmentation,  PreprocessingDomain::Audio,       ExtractAudioAugmentation},
    {gui::NodeType::Pitch,              PreprocessingDomain::Audio,       nullptr},  // CompilePitch reads it
    // Text (Arrow materializer path; extract shape only)
    {gui::NodeType::TextTokenizer,      PreprocessingDomain::Text,        ExtractTextTokenizerShape},
    {gui::NodeType::TFIDFVectorizer,    PreprocessingDomain::Text,        ExtractTextVectorizerShape},
    {gui::NodeType::TextVocabulary,     PreprocessingDomain::Text,        nullptr},
    {gui::NodeType::TextPadding,        PreprocessingDomain::Text,        nullptr},
    {gui::NodeType::NERSequenceBuilder, PreprocessingDomain::General,     nullptr},
    {gui::NodeType::TokenVocabulary,    PreprocessingDomain::Text,        nullptr},
    {gui::NodeType::POSVocabulary,      PreprocessingDomain::Text,        nullptr},
    {gui::NodeType::NERTagVocabulary,   PreprocessingDomain::Text,        nullptr},
    // TimeSeries (Phase 4)
    {gui::NodeType::TimeSeriesWindow,   PreprocessingDomain::TimeSeries,  nullptr},
    {gui::NodeType::TimeSeriesFeatures, PreprocessingDomain::TimeSeries,  nullptr},
    {gui::NodeType::TimeSeriesSplit,    PreprocessingDomain::TimeSeries,  nullptr},
    {gui::NodeType::SeasonalNaive,      PreprocessingDomain::TimeSeries,  nullptr},
    {gui::NodeType::Differencing,       PreprocessingDomain::TimeSeries,  nullptr},
};

} // anonymous namespace

bool GraphCompiler::IsPreprocessing(gui::NodeType type) const {
    for (const auto& spec : kPreprocessingSpecs) {
        if (spec.type == type) return true;
    }
    return false;
}

std::optional<PreprocessingDomain> GraphCompiler::GetPreprocessingNodeDomain(gui::NodeType type) {
    for (const auto& spec : kPreprocessingSpecs) {
        if (spec.type == type) {
            return spec.domain;
        }
    }
    return std::nullopt;
}

bool IsPictureStepNode(gui::NodeType type) {
    // A Quality Analyzer leaves pictures out and changes none.
    return type != gui::NodeType::QualityAnalyzer && GraphCompiler::GetPreprocessingNodeDomain(type) == PreprocessingDomain::Image;
}

CompiledLayer GraphCompiler::ExtractLayerConfig(const gui::MLNode& node) const {
    CompiledLayer layer;
    layer.type = node.type;
    layer.node_id = node.id;
    layer.name = gui::EffectiveNodeName(node);
    layer.parameters = node.parameters;

    // Unsupported sequential layers are retained in the compiled inventory so
    // placement and diagnostics can identify them. Do not interpret their
    // parameters here: legacy graphs may contain design-era encodings (for example
    // Conv2D padding="same") that have no executable ModelBuilder contract.
    const auto training_support =
        ResolvePipelineTrainingBackendSupport(node.type);
    if (!training_support.compile_supported &&
        training_support.mode ==
            PipelineTrainingBackendSupportMode::UnsupportedSequentialModelLayer) {
        return layer;
    }

    // Extract specific parameters
    switch (node.type) {
        case gui::NodeType::Dense: {
            DenseActivationConfiguration configuration;
            if (!ResolveDenseActivationConfiguration(
                    node.type, node.parameters, configuration)) {
                layer.units = static_cast<int>(configuration.dense_units);
            }
            break;
        }

        case gui::NodeType::TimeDistributed:
            layer.units = static_cast<int>(ParseSizeParam(
                node.parameters,
                "units",
                ParseSizeParam(node.parameters, "out_features", 0)));
            break;

        case gui::NodeType::Embedding:
            // Embedding params (num_embeddings, embedding_dim) stay in
            // the generic `parameters` map and are read by the training
            // executor. No dedicated fields on CompiledLayer to keep
            // the struct slim; the raw parameter passthrough is enough.
            break;

        case gui::NodeType::Conv1D:
        case gui::NodeType::Conv2D:
        case gui::NodeType::Conv3D:
        case gui::NodeType::DepthwiseConv2D:
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D:
        case gui::NodeType::MaxPool1D:
        case gui::NodeType::AvgPool1D:
            // The spatial rule resolves the geometry ("same" and "valid" are
            // words); a bad value becomes a compile issue in the shape loop.
            try {
                const auto g = spatial::ResolveGeometry(node.type, node.parameters, 0);
                layer.filters = g.channels_out;
                layer.kernel_size = g.kernel;
                layer.pool_size = g.kernel;
                layer.stride = g.stride;
                layer.padding = g.padding;
            } catch (const std::invalid_argument&) {
            }
            break;

        case gui::NodeType::BatchNorm:
        case gui::NodeType::Dropout:
        case gui::NodeType::LayerNorm:
            // The shared policy validates these raw persisted parameters and
            // ModelBuilder consumes the exact resolved values. Avoid a second
            // parser in CompiledLayer fields, which previously changed zero
            // Dropout/BatchNorm values into defaults.
            break;

        case gui::NodeType::LeakyReLU: {
            DenseActivationConfiguration configuration;
            if (!ResolveDenseActivationConfiguration(
                    node.type, node.parameters, configuration)) {
                layer.negative_slope = configuration.negative_slope;
            }
            break;
        }

        case gui::NodeType::ELU: {
            DenseActivationConfiguration configuration;
            if (!ResolveDenseActivationConfiguration(
                    node.type, node.parameters, configuration)) {
                layer.alpha = configuration.elu_alpha;
            }
            break;
        }

        case gui::NodeType::ConvTranspose2D:
            if (node.parameters.count("in_channels"))
                layer.in_channels = std::stoi(node.parameters.at("in_channels"));
            if (node.parameters.count("out_channels"))
                layer.filters = std::stoi(node.parameters.at("out_channels"));
            if (node.parameters.count("kernel_size"))
                layer.kernel_size = std::stoi(node.parameters.at("kernel_size"));
            if (node.parameters.count("stride"))
                layer.stride = std::stoi(node.parameters.at("stride"));
            if (node.parameters.count("padding"))
                layer.padding = std::stoi(node.parameters.at("padding"));
            if (node.parameters.count("output_padding"))
                layer.output_padding = std::stoi(node.parameters.at("output_padding"));
            break;

        case gui::NodeType::Upsample:
        case gui::NodeType::PixelShuffle:
            // The shared exact policy resolves parameters with sample shapes
            // in Compile, including diagnostics for nodes still Studio-blocked.
            break;

        default:
            break;
    }

    return layer;
}

void GraphCompiler::ExtractPreprocessing(
    const gui::MLNode& node,
    TrainingConfiguration& config) const
{
    for (const auto& spec : kPreprocessingSpecs) {
        if (spec.type == node.type) {
            if (spec.extractor) {
                spec.extractor(node, config);
            }
            return;
        }
    }
}

std::vector<size_t> GraphCompiler::InferOutputShape(
    const CompiledLayer& layer,
    const std::vector<size_t>& input_shape) const
{
    std::vector<size_t> output_shape;

    switch (layer.type) {
        case gui::NodeType::Dense:
            // Dense: [...] -> [units]
            output_shape = {static_cast<size_t>(layer.units)};
            break;

        case gui::NodeType::TimeDistributed: {
            const size_t units = layer.units > 0
                ? static_cast<size_t>(layer.units)
                : ParseSizeParam(layer.parameters, "units", 64);
            if (input_shape.size() >= 2) {
                output_shape = {input_shape[0], units};
            } else {
                output_shape = {units};
            }
            break;
        }

        case gui::NodeType::Embedding: {
            // Embedding: [seq_len] -> [seq_len, embedding_dim]
            // Input shape is the sequence length (from text dataset
            // max_length). Output adds the embedding_dim channel so a
            // downstream Flatten produces seq_len * embedding_dim.
            // Older graphs can omit the width. Match the editor and the built table.
            const auto width = ParseSizeParam(layer.parameters, "embedding_dim", kDefaultEmbeddingWidth);
            if (input_shape.empty())
                output_shape = {width};
            else
                output_shape = {input_shape.front(), width};
            break;
        }

        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::RNN: {
            const size_t hidden_size =
                ParseSizeParam(layer.parameters, "hidden_size", kDefaultRecurrentWidth);
            const bool bidirectional =
                ParseBoolParam(layer.parameters, "bidirectional", false);
            const bool return_sequences =
                ParseBoolParam(layer.parameters, "return_sequences", false);
            const size_t output_features =
                hidden_size * (bidirectional ? 2 : 1);

            if (return_sequences) {
                const size_t seq_len = input_shape.empty() ? 1 : input_shape[0];
                output_shape = {seq_len, output_features};
            } else {
                output_shape = {output_features};
            }
            break;
        }

        case gui::NodeType::Conv2D:
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D:
        case gui::NodeType::ConvTranspose2D:
        case gui::NodeType::GroupNorm:
        case gui::NodeType::InstanceNorm:
        case gui::NodeType::SqueezeExcitation:
        case gui::NodeType::AdaptiveAvgPool:
        case gui::NodeType::DepthwiseConv2D:
            // spatial_layer_shapes.h; the compile loop reports the reasons.
            try {
                output_shape = spatial::SampleShapeAfter(layer.type, layer.parameters, input_shape);
            } catch (const std::exception&) {
                output_shape = input_shape;
            }
            break;

        case gui::NodeType::Conv3D:
            try {
                output_shape = spatial::Conv3DSampleShapeAfter(layer.parameters, input_shape);
            } catch (const std::exception&) {
                output_shape = input_shape;
            }
            break;

        case gui::NodeType::GlobalMaxPool:
        case gui::NodeType::GlobalAvgPool: {
            // Global pooling: [H, W, C] -> [C]; a sequence's [steps, F] -> [F]
            // ([2F] for the mean + std statistics: the means, then the stds).
            const size_t widths = GivesMeanAndStd(layer.type, layer.parameters) ? 2 : 1;
            if (input_shape.size() >= 3) {
                output_shape = {widths * input_shape[2]};  // Just channels remain
            } else if (!input_shape.empty()) {
                output_shape = {widths * input_shape.back()};
            }
            break;
        }

        case gui::NodeType::Flatten:
            output_shape = {ShapeElementCount(input_shape)};
            break;

        case gui::NodeType::Reshape:
        case gui::NodeType::View:
        case gui::NodeType::Permute:
        case gui::NodeType::Squeeze:
        case gui::NodeType::Unsqueeze:
        case gui::NodeType::TensorBroadcastTo:
        case gui::NodeType::TensorExpand:
        case gui::NodeType::TensorIndexSelect: {
            std::string error;
            std::vector<int> ignored_dims;
            const bool ok = layer.type == gui::NodeType::Permute
                ? ResolvePermuteTargetShape(layer.parameters,
                                            input_shape,
                                            output_shape,
                                            ignored_dims,
                                            error)
                : ResolveShapeOpTargetShape(layer.type,
                                            layer.parameters,
                                            input_shape,
                                            output_shape,
                                            error);
            if (!ok) {
                spdlog::warn("GraphCompiler: {}", error);
                output_shape = input_shape;
            }
            break;
        }

        case gui::NodeType::TensorSum:
        case gui::NodeType::TensorMean:
        case gui::NodeType::TensorMax:
        case gui::NodeType::TensorMin:
        case gui::NodeType::TensorProd:
        case gui::NodeType::TensorVar:
        case gui::NodeType::TensorStd: {
            std::string error;
            if (!ResolveReductionTargetShape(layer.type,
                                             layer.parameters,
                                             input_shape,
                                             output_shape,
                                             error)) {
                spdlog::warn("GraphCompiler: {}", error);
                output_shape = input_shape;
            }
            break;
        }

        // Layers/activations that don't change shape
        case gui::NodeType::Dropout:
        case gui::NodeType::BatchNorm:
        case gui::NodeType::ReLU:
        case gui::NodeType::LeakyReLU:
        case gui::NodeType::PReLU:
        case gui::NodeType::SELU:
        case gui::NodeType::ELU:
        case gui::NodeType::GELU:
        case gui::NodeType::Swish:
        case gui::NodeType::Mish:
        case gui::NodeType::Hardswish:
        case gui::NodeType::Hardsigmoid:
        case gui::NodeType::ReLU6:
        case gui::NodeType::Sigmoid:
        case gui::NodeType::Tanh:
        case gui::NodeType::Softmax:
        case gui::NodeType::TensorAbs:
        case gui::NodeType::TensorExp:
        case gui::NodeType::TensorLog:
        case gui::NodeType::TensorSqrt:
        case gui::NodeType::TensorSign:
        case gui::NodeType::TensorPow:
        case gui::NodeType::TensorClip:
        case gui::NodeType::TensorCompare:
        case gui::NodeType::TensorLogicalMask:
            output_shape = input_shape;
            break;

        default:
            output_shape = input_shape;
            break;
    }

    return output_shape;
}

bool GraphCompiler::HasCycle(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links) const
{
    // Build adjacency list
    std::map<int, std::vector<int>> adj;
    for (const auto& node : nodes) {
        adj[node.id] = {};
    }
    for (const auto& link : links) {
        adj[link.from_node].push_back(link.to_node);
    }

    // DFS-based cycle detection
    std::set<int> white;  // Not visited
    std::set<int> gray;   // Currently visiting
    std::set<int> black;  // Fully processed

    for (const auto& node : nodes) {
        white.insert(node.id);
    }

    std::function<bool(int)> dfs = [&](int node_id) -> bool {
        white.erase(node_id);
        gray.insert(node_id);

        for (int neighbor : adj[node_id]) {
            if (gray.count(neighbor)) {
                // Back edge found - cycle exists
                return true;
            }
            if (white.count(neighbor) && dfs(neighbor)) {
                return true;
            }
        }

        gray.erase(node_id);
        black.insert(node_id);
        return false;
    };

    while (!white.empty()) {
        int node_id = *white.begin();
        if (dfs(node_id)) {
            return true;
        }
    }

    return false;
}

bool GraphCompiler::IsFullyConnected(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links) const
{
    if (nodes.empty()) return true;

    // BFS from first node
    std::set<int> visited;
    std::queue<int> queue;

    // Build undirected adjacency
    std::map<int, std::set<int>> adj;
    for (const auto& node : nodes) {
        adj[node.id] = {};
    }
    for (const auto& link : links) {
        adj[link.from_node].insert(link.to_node);
        adj[link.to_node].insert(link.from_node);
    }

    queue.push(nodes[0].id);
    visited.insert(nodes[0].id);

    while (!queue.empty()) {
        int node_id = queue.front();
        queue.pop();

        for (int neighbor : adj[node_id]) {
            if (!visited.count(neighbor)) {
                visited.insert(neighbor);
                queue.push(neighbor);
            }
        }
    }

    return visited.size() == nodes.size();
}

// ---------------------------------------------------------------------------
// Pin-connectivity validation
//
// The runtime path (TrainingExecutor) currently bypasses graph topology
// and reads the dataset by name from DataRegistry, so a graph with a
// disconnected Loss.Targets pin will train anyway and silently produce
// nonsense gradients. The architectural fix is the multi-day "walk
// pins, not registry" rewrite tracked in tofix.md. Until that lands,
// these compile-time checks make the canvas the source of truth: the
// user can't ship a graph whose required pins are unwired or whose
// label stream never reaches the loss.
//
// The checks here are deliberately conservative — they only flag
// situations that are unambiguously wrong. Anything that depends on
// runtime semantics (e.g. "this Tensor pin produces a label-shaped
// tensor in practice") is left alone to avoid false positives.
// ---------------------------------------------------------------------------

void GraphCompiler::ValidateRequiredInputsConnected(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) const
{
    // Build the set of input pin IDs that have at least one incoming link.
    std::unordered_set<int> connected_input_pins;
    connected_input_pins.reserve(links.size());
    for (const auto& link : links) {
        connected_input_pins.insert(link.to_pin);
    }

    // Walk every node's input pins and flag required ones with no incoming
    // link. Output pins are skipped intentionally — the existing pin
    // metadata defaults `is_required=true` on every output, which would
    // generate false positives for legitimately-optional outputs (LSTM's
    // Hidden, MultiHeadAttention's Attn Weights, DataSplit's Val/Test
    // streams when the user only trains). When those get explicit
    // `is_required=false` markers, output validation can join.
    for (const auto& node : nodes) {
        for (const auto& pin : node.inputs) {
            if (!pin.is_required) continue;
            if (connected_input_pins.count(pin.id) > 0) continue;

            std::ostringstream msg;
            msg << "Required input pin '" << pin.name
                << "' on node '" << node.name
                << "' has no incoming connection";
            AddIssue(config, IssueLevel::Error, msg.str(),
                     node.id, node.name,
                     errors::Compiler::InvalidConnectivity);
        }
    }
}

void GraphCompiler::ValidateRequiredOutputsConnected(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) const
{
    // Output-side symmetry of ValidateRequiredInputsConnected. Catches
    // "dangling" producers: a DataLoader whose Labels output goes
    // nowhere, a Normalize whose Output isn't consumed, etc. Only
    // outputs that were explicitly marked is_required=false (LSTM's
    // Hidden, attention's Attn Weights, DataSplit's Val/Test,
    // Output.Predictions, Optimizer.State) are skipped — everything
    // else must have at least one downstream consumer.
    std::unordered_set<int> connected_output_pins;
    connected_output_pins.reserve(links.size());
    for (const auto& link : links) {
        connected_output_pins.insert(link.from_pin);
    }
    // A feature node linked from a paired speech Data Loader's audio pin may
    // leave its output unlinked (TOFIX251 251.14): it gives the frames a run counts the
    // durations in. Compile reads one and names the others.
    std::unordered_set<int> frames_only;
    for (const auto& node : nodes)
        for (const gui::MLNode* feature : FeatureNodesOnSoundPins(node, nodes, links)) frames_only.insert(feature->id);

    for (const auto& node : nodes) {
        if (frames_only.count(node.id)) continue;
        for (const auto& pin : node.outputs) {
            if (!pin.is_required) continue;
            if (connected_output_pins.count(pin.id) > 0) continue;

            std::ostringstream msg;
            msg << "Required output pin '" << pin.name
                << "' on node '" << node.name
                << "' has no outgoing connection - the produced data is "
                   "never consumed";
            AddIssue(config, IssueLevel::Error, msg.str(),
                     node.id, node.name,
                     errors::Compiler::InvalidConnectivity);
        }
    }
}

void GraphCompiler::ValidateLossTargetsReachLabels(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) const
{
    // Build a quick (node_id, pin_id) → pin lookup so we can recover pin
    // type during the BFS. NodePin IDs are unique across the graph, so a
    // flat pin_id → pointer map is enough.
    std::unordered_map<int, const gui::NodePin*> pin_by_id;
    std::unordered_map<int, int> pin_to_node;  // pin_id → owning node_id
    for (const auto& node : nodes) {
        for (const auto& pin : node.inputs) {
            pin_by_id[pin.id] = &pin;
            pin_to_node[pin.id] = node.id;
        }
        for (const auto& pin : node.outputs) {
            pin_by_id[pin.id] = &pin;
            pin_to_node[pin.id] = node.id;
        }
    }

    // Reverse adjacency: input pin ID → list of upstream output pin IDs
    // feeding it. Lets us walk backwards from any input pin.
    std::unordered_map<int, std::vector<int>> upstream_outputs;
    upstream_outputs.reserve(links.size());
    for (const auto& link : links) {
        upstream_outputs[link.to_pin].push_back(link.from_pin);
    }

    // Node-id → vector<input pin id> so that when BFS arrives at a node
    // (via an output pin), we can step into its inputs and continue the
    // walk upstream through the node's own inputs.
    std::unordered_map<int, std::vector<int>> node_input_pins;
    node_input_pins.reserve(nodes.size());
    for (const auto& node : nodes) {
        std::vector<int> ids;
        ids.reserve(node.inputs.size());
        for (const auto& pin : node.inputs) ids.push_back(pin.id);
        node_input_pins[node.id] = std::move(ids);
    }

    // For each loss node, find its Targets input pin (the one tagged
    // PinType::Labels) and BFS backwards. If no ancestor output pin is
    // PinType::Labels, the targets stream isn't real labels — the user
    // wired Targets to something else (a model layer's Tensor output,
    // a random preprocessing tensor, etc.). That's the canonical "pin
    // is fooling user" case.
    // A Data Loader's saved pins are targets too, whatever they hold
    // (TOFIX222): Compile binds the one that reaches the targets.
    const std::unordered_set<int> field_pins = SavedPinIds(nodes);
    // So are the rows the model reads (input_as_answer.h), which leave by a Data
    // Loader's other pin, with data steps only on the way.
    std::unordered_set<int> learns_data;
    if (std::none_of(nodes.begin(), nodes.end(), gui::IsPairedSpeechDataInput)) {
        const GraphKinds kinds = KindsOf([this](const gui::MLNode& node) { return IsModelNode(node); });
        for (const auto& node : nodes)
            if (node.type == gui::NodeType::DataLoader && !gui::HasSavedPins(node))
                for (const int loss : FindDataAsAnswer(node, {}, nodes, links, kinds).losses) learns_data.insert(loss);
    }
    for (const auto& node : nodes) {
        if (!IsLossNode(node) || learns_data.count(node.id) > 0) continue;
        // The clips themselves as targets, and every target of a loss on
        // sound, are CompileSoundParts' to check (TOFIX251 251.21d), and what
        // says which rows are the same CheckMatchingPairs' (TOFIX222).
        if (IsSoundLossType(node.type) || LossComparesPairs(node.type) ||
            (LossReadsTargetLengths(node.type) && ClipsWireInto(node, LossTargetsPin(node), nodes, links)))
            continue;

        // Identify Targets pin. Every loss node above creates the
        // Targets input as PinType::Labels (see node_editor_nodes.cpp);
        // older graphs may have it as PinType::Tensor — fall back to
        // matching by name.
        const gui::NodePin* targets_pin = LossTargetsPin(node);
        if (!targets_pin) continue;  // Loss with no Targets input — can't check.

        // If the Targets pin is unconnected, the required-input check
        // will have already flagged it; skip to avoid duplicate errors.
        if (upstream_outputs.find(targets_pin->id) == upstream_outputs.end()) {
            continue;
        }

        // BFS backwards from targets_pin. State is the queue of input
        // pin IDs to walk upstream from. visited tracks visited input
        // pin IDs to bound the walk.
        std::queue<int> queue;
        std::unordered_set<int> visited_inputs;
        queue.push(targets_pin->id);
        visited_inputs.insert(targets_pin->id);

        bool found_labels_source = false;
        while (!queue.empty() && !found_labels_source) {
            int input_pin_id = queue.front();
            queue.pop();

            auto it = upstream_outputs.find(input_pin_id);
            if (it == upstream_outputs.end()) continue;

            for (int upstream_out_pin_id : it->second) {
                auto pin_it = pin_by_id.find(upstream_out_pin_id);
                if (pin_it == pin_by_id.end()) continue;
                if (pin_it->second->type == gui::PinType::Labels || field_pins.count(upstream_out_pin_id) > 0) {
                    found_labels_source = true;
                    break;
                }
                // Not a Labels source itself — keep walking upstream
                // through this output pin's owning node's inputs.
                auto owner_it = pin_to_node.find(upstream_out_pin_id);
                if (owner_it == pin_to_node.end()) continue;
                auto inputs_it = node_input_pins.find(owner_it->second);
                if (inputs_it == node_input_pins.end()) continue;
                for (int upstream_in_pin_id : inputs_it->second) {
                    if (visited_inputs.insert(upstream_in_pin_id).second) {
                        queue.push(upstream_in_pin_id);
                    }
                }
            }
        }

        if (!found_labels_source) {
            std::ostringstream msg;
            msg << "The Targets of '" << node.name
                << "' come from no pin of the Data Loader, so there is no "
                   "answer to compare the model with: wire its Labels, or the "
                   "pin the model reads, straight to Targets.";
            AddIssue(config, IssueLevel::Error, msg.str(),
                     node.id, node.name,
                     errors::Compiler::InvalidConnectivity);
        }
    }
}

void GraphCompiler::ValidateLossPredictionsReachModel(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) const
{
    // Symmetric to ValidateLossTargetsReachLabels: BFS upstream from
    // each Loss node's Predictions pin, but the success criterion is
    // "ancestor node is a model layer or Output node" instead of
    // "ancestor pin is PinType::Labels". Catches the case where a user
    // wires Predictions to a dataset/source path, a Normalize output, or
    // (worst) the Labels stream — all of which would silently train
    // garbage before the runtime fix lands.
    std::unordered_map<int, int> pin_to_node;  // pin_id → owning node_id
    for (const auto& node : nodes) {
        for (const auto& pin : node.inputs)  pin_to_node[pin.id] = node.id;
        for (const auto& pin : node.outputs) pin_to_node[pin.id] = node.id;
    }

    std::unordered_map<int, std::vector<int>> upstream_outputs;
    upstream_outputs.reserve(links.size());
    for (const auto& link : links) {
        upstream_outputs[link.to_pin].push_back(link.from_pin);
    }

    std::unordered_map<int, std::vector<int>> node_input_pins;
    node_input_pins.reserve(nodes.size());
    for (const auto& node : nodes) {
        std::vector<int> ids;
        ids.reserve(node.inputs.size());
        for (const auto& pin : node.inputs) ids.push_back(pin.id);
        node_input_pins[node.id] = std::move(ids);
    }

    // Build node_id → node* lookup so the BFS can check owning node
    // type without a linear search per visited pin.
    std::unordered_map<int, const gui::MLNode*> node_by_id;
    node_by_id.reserve(nodes.size());
    for (const auto& node : nodes) node_by_id[node.id] = &node;

    for (const auto& node : nodes) {
        // A loss that compares pairs takes a Paired Embeddings only, which
        // CheckMatchingPairs says (TOFIX222).
        if (!IsLossNode(node) || LossComparesPairs(node.type)) continue;

        // Predictions is the FIRST input on every loss node above —
        // it's PinType::Tensor. Match by name "Predictions" for older
        // graphs that may not preserve ordering.
        const gui::NodePin* predictions_pin = nullptr;
        for (const auto& pin : node.inputs) {
            if (pin.name == "Predictions") {
                predictions_pin = &pin;
                break;
            }
        }
        if (!predictions_pin && !node.inputs.empty()) {
            // Fall back to the first input pin — older loss nodes may
            // not have set the name explicitly.
            predictions_pin = &node.inputs[0];
        }
        if (!predictions_pin) continue;

        // Already-flagged disconnect — skip to avoid duplicate errors.
        if (upstream_outputs.find(predictions_pin->id) == upstream_outputs.end()) {
            continue;
        }

        std::queue<int> queue;
        std::unordered_set<int> visited_inputs;
        queue.push(predictions_pin->id);
        visited_inputs.insert(predictions_pin->id);

        bool found_model_source = false;
        while (!queue.empty() && !found_model_source) {
            int input_pin_id = queue.front();
            queue.pop();

            auto it = upstream_outputs.find(input_pin_id);
            if (it == upstream_outputs.end()) continue;

            for (int upstream_out_pin_id : it->second) {
                auto owner_it = pin_to_node.find(upstream_out_pin_id);
                if (owner_it == pin_to_node.end()) continue;
                auto node_it = node_by_id.find(owner_it->second);
                if (node_it == node_by_id.end()) continue;

                const gui::MLNode* upstream_node = node_it->second;
                if (IsOutputNodeType(upstream_node->type) ||
                    IsModelLayer(upstream_node->type) ||
                    IsTrainableExtensionLayer(*upstream_node)) {
                    found_model_source = true;
                    break;
                }

                // Activation nodes (ReLU/Sigmoid/etc.) are NOT in
                // IsModelLayer but a chain ending Activation → Loss
                // is legitimate (the Activation's own input traces
                // back to a model layer). Keep walking upstream
                // through this node's inputs.
                auto inputs_it = node_input_pins.find(owner_it->second);
                if (inputs_it == node_input_pins.end()) continue;
                for (int upstream_in_pin_id : inputs_it->second) {
                    if (visited_inputs.insert(upstream_in_pin_id).second) {
                        queue.push(upstream_in_pin_id);
                    }
                }
            }
        }

        if (!found_model_source) {
            std::ostringstream msg;
            msg << "Loss node '" << node.name
                << "' has its Predictions pin wired, but the upstream "
                   "chain never passes through a model layer or Output "
                   "node. The loss is being computed against a "
                   "non-prediction tensor (often the Labels stream "
                   "wired by mistake, or a raw DataInput tensor with "
                   "no model in between).";
            AddIssue(config, IssueLevel::Error, msg.str(),
                     node.id, node.name,
                     errors::Compiler::InvalidConnectivity);
        }
    }
}

void GraphCompiler::ValidateLabelsStayOutOfModel(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) const
{
    // The model's forward hands the batch's features to every edge a data
    // step has that does not end on the loss's targets (GraphExecutableModel
    // ::Forward), so a Labels pin wired into a layer would feed it the
    // features; and a model given its labels learns to copy them. Downstream
    // of each Labels output: data and preprocessing steps are walked through,
    // a loss or a metric (Training) ends the walk, a node of the model is
    // refused by name. Labels that enter a step by its Labels input leave by
    // its Labels output, which starts its own walk (a Data Split's or a Data
    // Loader's other outputs carry the data); a step without one (One Hot
    // Encode) gives them on what it has.
    std::unordered_map<int, const gui::MLNode*> node_by_id;
    for (const auto& node : nodes) node_by_id[node.id] = &node;
    std::unordered_map<int, std::vector<const gui::NodeLink*>> next_links;  // output pin id -> its links
    for (const auto& link : links) next_links[link.from_pin].push_back(&link);
    const auto keeps_labels_apart = [](const gui::MLNode& node, int input_pin) {
        const auto is_labels = [](const gui::NodePin& pin) { return pin.type == gui::PinType::Labels; };
        return std::any_of(node.outputs.begin(), node.outputs.end(), is_labels) &&
               std::any_of(node.inputs.begin(), node.inputs.end(),
                           [&](const gui::NodePin& pin) { return pin.id == input_pin && is_labels(pin); });
    };
    std::unordered_set<int> refused;
    for (const auto& source : nodes) {
        for (const auto& pin : source.outputs) {
            if (pin.type != gui::PinType::Labels) continue;
            std::queue<const gui::NodeLink*> queue;
            std::unordered_set<int> visited;  // input pins
            if (const auto it = next_links.find(pin.id); it != next_links.end())
                for (const auto* link : it->second) queue.push(link);
            while (!queue.empty()) {
                const gui::NodeLink& link = *queue.front();
                queue.pop();
                if (!visited.insert(link.to_pin).second) continue;
                const auto found = node_by_id.find(link.to_node);
                if (found == node_by_id.end()) continue;
                const gui::MLNode& node = *found->second;
                if (IsLossNode(node) || RegisteredCategory(node) == gui::NodeCategory::Training) continue;
                if (IsModelNode(node)) {
                    if (refused.insert(node.id).second)
                        AddIssue(config, IssueLevel::Error,
                                 "'" + node.name + "' reads the labels ('" + source.name + "' " + pin.name +
                                     "): a model that reads its labels learns to copy them. Wire Labels only to a "
                                     "loss's targets or a metric.",
                                 node.id, node.name, errors::Compiler::InvalidConnectivity);
                    continue;
                }
                if (keeps_labels_apart(node, link.to_pin)) continue;
                for (const auto& out : node.outputs)
                    if (const auto it = next_links.find(out.id); it != next_links.end())
                        for (const auto* next : it->second) queue.push(next);
            }
        }
    }
}

std::map<int, std::vector<size_t>> GraphCompiler::CompileFieldBinding(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const gui::MLNode* dataset_node,
    const gui::MLNode* field_node,
    TrainingConfiguration& config) const
{
    // A set of recordings with their texts gives its columns on the field
    // node's saved pins (TOFIX251 251.13, 251.13b; TOFIX222); its settings are
    // the Data Input's (`dataset_node`). From each pin, data and preprocessing steps are walked
    // through (for the audio, the feature node and Normalize, which the
    // batcher applies); a node of the model makes the part an input, a
    // loss's targets reached through steps only make it that loss's target
    // (a part may be both: an input of the model and another loss's target,
    // 251.15). What a run cannot read is refused here, each by name.
    std::map<int, std::vector<size_t>> start_shapes;
    if (!dataset_node || !field_node || !gui::IsPairedSpeechDataInput(*dataset_node)) return start_shapes;
    const gui::MLNode& source = *dataset_node;
    const auto parameter = [&source](const char* key, const char* fallback) {
        const auto it = source.parameters.find(key);
        return it == source.parameters.end() || it->second.empty() ? std::string(fallback) : it->second;
    };
    const bool lowercase = parameter("audio_lowercase", "true") != "false";
    AudioDurationsMode durations_mode = AudioDurationsMode::Align;
    ReadAudioDurationsMode(parameter("audio_durations", "align"), durations_mode);

    // The set as loaded (unknown until it is): the longest text in
    // characters gives the text and durations pins their steps (1 until
    // then, as a token graph without a length), whether it has speakers,
    // and what the run fits on the Train rows (the batcher's own fits): the
    // speaker map, the character vocabulary. Kept between compiles.
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    const AudioManifest* manifest = clips && clips->manifest && clips->manifest->paired ? clips->manifest.get() : nullptr;
    const PairedSpeechSetFacts facts =
        manifest ? PairedSpeechSetFactsOf(*manifest, AudioTrainingSplit(config), lowercase, source.name)
                 : PairedSpeechSetFacts{};
    config.field_rows = facts.rows;
    const RecordingColumns columns = manifest ? manifest->columns : RecordingColumns();

    const std::string quoted = "'" + source.name + "'";
    const GraphKinds kinds = KindsOf([this](const gui::MLNode& node) { return IsModelNode(node); });
    std::vector<std::pair<std::string, PinReach>> reached;  // of the parts, in the pins' order
    std::vector<std::vector<std::string>> named;            // the columns each reads
    const SavedPins saved = ReadRecordingPins(links, *field_node, config);
    const std::vector<DataPin>& pins = saved.loader.pins;
    config.loader_pins = saved.loader;
    // The pins that read the set's Text and its Category as they are.
    const auto reads = [&pins](size_t i, const char* type, const std::string& column) {
        return pins[i].type == type && !column.empty() && pins[i].columns == std::vector<std::string>{column};
    };
    std::vector<bool> refused_wire(pins.size(), false);
    bool speaker_wired = false;
    for (size_t i = 0; i < pins.size(); ++i) {
        const DataPin& of = pins[i];
        const auto type = TypesOfData::Instance().Find(of.type);
        CompiledFieldPin field;
        field.name = of.name;
        field.type = of.type;
        field.pin_id = saved.ids[i];
        field.lengths_padded = type->join == TypeOfData::Join::Fill;
        field.dtype = of.stored_as.value_or(type->stored_as.front());
        if (of.type == kTextType) field.pad_id = kSpeechTextPadId;
        const PinReach reach = field.pin_id >= 0 ? ReachOfPin(field.pin_id, nodes, links, kinds) : PinReach{};
        // A part that only says which rows are the same is CheckMatchingPairs'
        // to judge: one other than the text is refused there (TOFIX222).
        const bool only_same_item = !reach.input && reach.target &&
                                    std::all_of(reach.target_losses.begin(), reach.target_losses.end(),
                                                [&](int id) { return LossComparesPairs(FindNodeById(id, nodes)->type); });
        const bool wired = field.pin_id >= 0 && !only_same_item &&
                           std::any_of(links.begin(), links.end(),
                                       [&](const gui::NodeLink& link) { return link.from_pin == field.pin_id; });
        field.role = reach.input ? FieldRole::Input : reach.target ? FieldRole::Target : FieldRole::Unwired;
        refused_wire[i] = only_same_item && of.type != kTextType;
        // The longest text in characters is a list's steps too: a number a character.
        const size_t steps = of.cut_after > 0 ? std::min(facts.longest_text, static_cast<size_t>(of.cut_after)) : facts.longest_text;
        if (field.pin_id >= 0 && of.type != kSoundType)
            start_shapes[field.pin_id] = field.lengths_padded ? std::vector<size_t>{steps} : std::vector<size_t>{};

        if (wired && of.type == kCategoryType && manifest && columns.speaker.empty() && !reads(i, kCategoryType, columns.text)) {
            refused_wire[i] = true;
            AddIssue(config, IssueLevel::Error,
                     "The " + of.name + " pin is wired, but the set has no speaker column: pick its speaker column on " +
                         quoted + ", or unwire the pin",
                     source.id, source.name, errors::Compiler::InvalidConnectivity);
        }
        // A1 (TOFIX251 251.16a): in Align mode the durations are found in
        // the model, and the set gives none.
        if (wired && of.type == kNumberListType && durations_mode == AudioDurationsMode::Align) {
            refused_wire[i] = true;
            AddIssue(config, IssueLevel::Error,
                     "In Align mode the durations come from a Monotonic Alignment node, not from " + quoted +
                         ": wire the Monotonic Alignment node's Durations output where the " + of.name + " pin goes, or "
                         "choose From a column on " +
                         quoted + ".",
                     source.id, source.name, errors::Compiler::InvalidConnectivity);
        }
        reached.emplace_back(of.name, reach);
        named.push_back(of.columns);
        speaker_wired = speaker_wired || (wired && reads(i, kCategoryType, columns.speaker));
        config.fields.push_back(std::move(field));
    }
    if (manifest) CheckRecordingPins(*field_node, saved, refused_wire, columns, config);

    // A2 (TOFIX251 251.16a, ruling Q1): an aligner finds the durations; a
    // set that reads them from a column has them already.
    if (durations_mode == AudioDurationsMode::Column) {
        for (const auto& node : nodes) {
            if (node.type != gui::NodeType::MonotonicAlignment) continue;
            AddIssue(config, IssueLevel::Error,
                     "Monotonic Alignment '" + node.name + "' finds the durations, and " + quoted +
                         " reads them from the column '" + parameter("audio_durations_col", "durations") +
                         "': choose Align on " + quoted + ", or remove the Monotonic Alignment node.",
                     node.id, node.name, errors::Compiler::InvalidConnectivity);
        }
        for (const auto& node : nodes)
            if (node.type == gui::NodeType::VoiceActivity)
                AddIssue(config, IssueLevel::Error, "'" + node.name + "': " + kSpeechSilenceDurationsRefusal, node.id,
                         node.name, errors::Compiler::InvalidConnectivity);
    }

    BindTargetParts(reached, named, nodes, links, config);
    CheckPaddedTargets(nodes, links, config);

    // The Validation and Test rows come from the Data Split's ratios.
    if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied()) {
        const gui::MLNode* split = FindNodeById(config.data_split_node_id, nodes);
        AddIssue(config, IssueLevel::Error,
                 quoted + " is paired speech, and a Validation or Test Dataset wired to the Data Split is not read for "
                 "it yet: unwire it, and let the Data Split's ratios give the Validation and Test rows",
                 split ? split->id : source.id, split ? split->name : source.name,
                 errors::Compiler::InvalidConnectivity);
    }

    if (!manifest) return start_shapes;

    // Q2: an unseen speaker reads as id -1, which no Embedding row and no
    // class has: a wired speaker pin needs every speaker in Train.
    // The pin's reader checks again when it fits the map (the file may
    // change before the run), in the same words.
    if (facts.has_speakers && speaker_wired) {
        if (std::string refusal = UnseenSpeakersRefusal(facts.unseen_validation, facts.unseen_test); !refusal.empty())
            AddIssue(config, IssueLevel::Error, std::move(refusal), source.id, source.name, errors::Data::InvalidSplit);
    }

    // Q8: an Embedding the text or the speaker reaches first needs a row per
    // id the run gives it.
    for (const auto& [type, column, needed, what] :
         {std::tuple{kTextType, columns.text, facts.vocabulary,
                     std::string("the text has ") + std::to_string(facts.vocabulary) +
                         " tokens (the Train rows' characters and 4 special ones)"},
          std::tuple{kCategoryType, columns.speaker, facts.speakers,
                     std::string("the Train rows have ") + std::to_string(facts.speakers) + " speakers"}}) {
        if (needed == 0) continue;
        std::vector<const gui::MLNode*> readers;
        for (size_t i = 0; i < pins.size(); ++i)
            if (reads(i, type, column)) readers.insert(readers.end(), reached[i].second.readers.begin(), reached[i].second.readers.end());
        for (const gui::MLNode* reader : readers) {
            if (reader->type != gui::NodeType::Embedding) continue;
            long long rows = 10000;  // the model builder's default
            if (const auto it = reader->parameters.find("num_embeddings"); it != reader->parameters.end()) {
                try {
                    rows = std::stoll(it->second);
                } catch (const std::exception&) {
                }
            }
            if (rows >= static_cast<long long>(needed)) continue;
            AddIssue(config, IssueLevel::Error,
                     "'" + reader->name + "' has " + std::to_string(rows) + " rows (num_embeddings), and " + what +
                         ": set num_embeddings to at least " + std::to_string(needed),
                     reader->id, reader->name, errors::Compiler::InvalidParameter);
        }
    }
    return start_shapes;
}

void GraphCompiler::ValidateOptimizerReachesLoss(
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    TrainingConfiguration& config) const
{
    // Closes the last visible pin vector in the compile → loss → optimizer
    // chain. The pin-type system's "Tensor is universal" rule means the
    // user CAN wire a Dense.Output (Tensor) directly into Optimizer.Loss
    // (Loss) — the ImNodes link validation won't block it. The required-
    // input check then passes because the pin has SOME incoming wire.
    // Without this BFS, a graph with Optimizer.Loss fed by a random
    // tensor would train with nonsense gradients.
    std::unordered_map<int, int> pin_to_node;
    for (const auto& node : nodes) {
        for (const auto& pin : node.inputs)  pin_to_node[pin.id] = node.id;
        for (const auto& pin : node.outputs) pin_to_node[pin.id] = node.id;
    }

    std::unordered_map<int, std::vector<int>> upstream_outputs;
    upstream_outputs.reserve(links.size());
    for (const auto& link : links) {
        upstream_outputs[link.to_pin].push_back(link.from_pin);
    }

    std::unordered_map<int, std::vector<int>> node_input_pins;
    node_input_pins.reserve(nodes.size());
    for (const auto& node : nodes) {
        std::vector<int> ids;
        ids.reserve(node.inputs.size());
        for (const auto& pin : node.inputs) ids.push_back(pin.id);
        node_input_pins[node.id] = std::move(ids);
    }

    std::unordered_map<int, const gui::MLNode*> node_by_id;
    node_by_id.reserve(nodes.size());
    for (const auto& node : nodes) node_by_id[node.id] = &node;

    for (const auto& node : nodes) {
        if (!IsSupportedOptimizerNodeType(node.type)) continue;

        // Optimizer nodes have a single Loss-typed input pin. Match by
        // PinType first (cleanest) with a name fallback for older graphs.
        const gui::NodePin* loss_pin = nullptr;
        for (const auto& pin : node.inputs) {
            if (pin.type == gui::PinType::Loss) { loss_pin = &pin; break; }
        }
        if (!loss_pin) {
            for (const auto& pin : node.inputs) {
                if (pin.name == "Loss") { loss_pin = &pin; break; }
            }
        }
        if (!loss_pin) continue;

        // Disconnect is handled by the required-input check.
        if (upstream_outputs.find(loss_pin->id) == upstream_outputs.end()) {
            continue;
        }

        std::queue<int> queue;
        std::unordered_set<int> visited_inputs;
        queue.push(loss_pin->id);
        visited_inputs.insert(loss_pin->id);

        bool found_loss_node = false;
        while (!queue.empty() && !found_loss_node) {
            int input_pin_id = queue.front();
            queue.pop();

            auto it = upstream_outputs.find(input_pin_id);
            if (it == upstream_outputs.end()) continue;

            for (int upstream_out_pin_id : it->second) {
                auto owner_it = pin_to_node.find(upstream_out_pin_id);
                if (owner_it == pin_to_node.end()) continue;
                auto node_it = node_by_id.find(owner_it->second);
                if (node_it == node_by_id.end()) continue;

                if (IsLossNode(*node_it->second)) {
                    found_loss_node = true;
                    break;
                }

                // Not a loss node — keep walking. Unlikely to hit in
                // practice (optimizer is normally one hop from a loss)
                // but the walk stays general for the edge case where
                // the user inserted something between loss and
                // optimizer.
                auto inputs_it = node_input_pins.find(owner_it->second);
                if (inputs_it == node_input_pins.end()) continue;
                for (int upstream_in_pin_id : inputs_it->second) {
                    if (visited_inputs.insert(upstream_in_pin_id).second) {
                        queue.push(upstream_in_pin_id);
                    }
                }
            }
        }

        if (!found_loss_node) {
            std::ostringstream msg;
            msg << "Optimizer node '" << node.name
                << "' has its Loss pin wired, but the upstream chain "
                   "never passes through a loss function (MSELoss, "
                   "CrossEntropyLoss, etc.). The optimizer will "
                   "backprop from a non-loss tensor — training is "
                   "meaningless.";
            AddIssue(config, IssueLevel::Error, msg.str(),
                     node.id, node.name,
                     errors::Compiler::InvalidConnectivity);
        }
    }
}

void ResolveProjectRelativePaths(TrainingConfiguration& config, const std::string& project_root) {
    if (project_root.empty()) return;
    const std::filesystem::path root(project_root);
    const auto absolute = [&](std::string& path) {
        if (!path.empty() && std::filesystem::path(path).is_relative())
            path = (root / path).lexically_normal().string();
    };
    if (config.embedding_output) absolute(config.embedding_output_path);
    for (auto& layer : config.layers) {
        for (const char* key : {"weights_file", "embedding_weights_file"}) {
            auto it = layer.parameters.find(key);
            if (it != layer.parameters.end()) absolute(it->second);
        }
    }
    absolute(config.initialize_from_checkpoint);
    absolute(config.initialize_from_weights_file);
    absolute(config.checkpoint_dir);  // a DataLoader's typed checkpoint folder
}

// A Length Regulator (TOFIX251 251.16; design tofix251_s16 sections 3, 5, 7
// and 17): its inputs, the part whose frames it makes, its output shape.
std::vector<size_t> GraphCompiler::CompileLengthRegulator(
    const gui::MLNode& node, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
    const std::unordered_map<int, std::vector<size_t>>& pin_shapes, TrainingConfiguration& config,
    CompiledLayer& layer) const {
    const std::string name = "Length Regulator '" + node.name + "'";
    const auto refuse = [&](const std::string& words, const std::string& code) {
        AddIssue(config, IssueLevel::Error, words, node.id, node.name, code);
    };
    const auto shape_from = [&](const gui::NodeLink* link) -> const std::vector<size_t>* {
        if (!link) return nullptr;
        const auto found = pin_shapes.find(link->from_pin);
        return found == pin_shapes.end() ? nullptr : &found->second;
    };
    const gui::NodeLink* encodings = LinkInto(node, 0, links);
    const gui::NodeLink* durations = LinkInto(node, 1, links);
    const gui::NodeLink* predicted = LinkInto(node, 2, links);

    // Encodings: one vector per character (R4).
    const std::vector<size_t>* encoded = shape_from(encodings);
    size_t characters = 1, features = 1;
    if (encoded && encoded->size() == 2) {
        characters = (*encoded)[0];
        features = (*encoded)[1];
    } else if (encodings && encoded) {
        refuse(name + " needs Encodings of one vector per character, [batch, characters, features]; it gets [" +
                   ShapeListText(*encoded) + "]: wire it after a layer that keeps the characters, such as a "
                   "Transformer Encoder.",
               errors::Compiler::TensorShapeMismatch);
    } else if (!encodings) {
        refuse(name + " needs Encodings of one vector per character, [batch, characters, features]; it gets "
                   "nothing: wire it after a layer that keeps the characters, such as a Transformer Encoder.",
               errors::Compiler::InvalidConnectivity);
    }

    // Durations (R1), both from the text's rows (R5): the durations pin's, or
    // a Monotonic Alignment's whose Means come from the text (251.16a).
    const CompiledFieldPin* text = config.FieldOfType(kTextType);
    if (!durations) {
        refuse(name + " has nothing on its Durations pin: wire a pin of number lists of the Data Loader, one number a "
                   "character, or a Monotonic Alignment node's Durations output.",
               errors::Compiler::InvalidConnectivity);
    } else if (encodings && (!ComesFromPin(encodings, text ? text->pin_id : -1, links) ||
                             !DurationsOfTheText(*durations, nodes, links, config))) {
        refuse(name + ": its Durations and its Encodings come from different texts: both must come from the Data "
                   "Loader's text pin.",
               errors::Compiler::InvalidConnectivity);
    }

    // Predicted durations: one value per character (R6), in the form the
    // head's loss trains (R7); unwired, Speak cannot run the model (W1).
    const std::string form = [&] {
        const auto it = node.parameters.find("predicted_form");
        return it == node.parameters.end() || it->second.empty() ? std::string("log1p") : it->second;
    }();
    if (form != "log1p" && form != "frames") {
        refuse(name + ": Predicted Form must be log1p or frames, got '" + form + "'.",
               errors::Compiler::InvalidParameter);
    }
    if (const auto scale = node.parameters.find("duration_scale");
        scale != node.parameters.end() && !scale->second.empty()) {
        float value = 0.0f;
        try {
            value = std::stof(scale->second);
        } catch (const std::exception&) {
            value = 0.0f;
        }
        if (!(value >= 0.25f && value <= 4.0f)) {
            refuse(name + ": Duration Scale must be a number from 0.25 to 4, got '" + scale->second + "'.",
                   errors::Compiler::InvalidParameter);
        }
    }
    // The aligner's prior (TOFIX251 251.16a): a regulator of the same Means a
    // Monotonic Alignment reads only trains the aligner and is never spoken.
    // It needs no Predicted durations while another Length Regulator has
    // them (the one Speak runs); with none, every regulator keeps the warning.
    const auto aligner_prior = [&]() {
        if (!encodings) return false;
        bool reads_aligner_means = false, another_speaks = false;
        for (const gui::MLNode& other : nodes) {
            const bool aligner = other.type == gui::NodeType::MonotonicAlignment && !other.inputs.empty();
            const bool speaking = other.id != node.id && other.type == gui::NodeType::LengthRegulator &&
                                  other.inputs.size() > 2;
            for (const gui::NodeLink& link : links) {
                if (aligner && link.to_pin == other.inputs.front().id && link.from_pin == encodings->from_pin)
                    reads_aligner_means = true;
                if (speaking && link.to_pin == other.inputs[2].id) another_speaks = true;
            }
        }
        return reads_aligner_means && another_speaks;
    };
    if (!predicted) {
        layer.aligner_prior = aligner_prior();
        if (!layer.aligner_prior)
            AddIssue(config, IssueLevel::Warning,
                     name + " has no Predicted durations: the model trains, and Speak cannot run it. Wire a "
                            "duration head to Predicted durations to make it speak.",
                     node.id, node.name, errors::Compiler::InvalidConnectivity);
    } else {
        const std::vector<size_t>* head = shape_from(predicted);
        const bool characters_known = encoded && encoded->size() == 2;
        const bool one_each = head && !head->empty() && (!characters_known || (*head)[0] == characters) &&
                              (head->size() == 1 || (head->size() == 2 && (*head)[1] == 1));
        if (head && !one_each) {
            refuse(name + " needs Predicted durations of one value per character, [batch, characters] or [batch, "
                       "characters, 1]; it gets [" +
                       ShapeListText(*head) + "]: use a Time Distributed head with 1 unit.",
                   errors::Compiler::TensorShapeMismatch);
        }
        // The head's loss on the durations part, or on a Monotonic
        // Alignment's Durations (251.16a).
        for (const CompiledLoss& loss : config.losses) {
            if (!config.LearnsDurations(loss)) continue;
            const bool trains_head = std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                return link.to_node == loss.node_id && link.to_pin == loss.prediction_pin_id &&
                       link.from_pin == predicted->from_pin;
            });
            if (!trains_head) continue;
            const bool loss_log1p = LossTargetsLog1p(loss.params);
            if (loss_log1p == (form == "log1p")) continue;
            const std::string loss_name = [&] {
                const gui::MLNode* found = FindNodeById(loss.node_id, nodes);
                return found ? found->name : loss.label;
            }();
            refuse(name + " reads Predicted durations as " + (form == "log1p" ? "log(1 + frames)" : "frames") +
                       ", and '" + loss_name + "' trains that head on " +
                       (loss_log1p ? "log(1 + frames)" : "frames as they are") + ": set the same form on both.",
                   errors::Compiler::InvalidParameter);
        }
    }

    // The frames it makes: the padded part the losses after it read as their
    // targets (R2: none; R3: two), found downstream through any nodes.
    std::vector<int> losses_after;
    {
        std::queue<int> queue;
        std::unordered_set<int> seen;
        queue.push(node.id);
        while (!queue.empty()) {
            const int at = queue.front();
            queue.pop();
            if (!seen.insert(at).second) continue;
            for (const auto& link : links) {
                if (link.from_node != at) continue;
                const auto compiled = std::find_if(config.losses.begin(), config.losses.end(),
                                                   [&](const CompiledLoss& loss) { return loss.node_id == link.to_node; });
                if (compiled != config.losses.end()) {
                    if (link.to_pin == compiled->prediction_pin_id) losses_after.push_back(compiled->node_id);
                    continue;
                }
                queue.push(link.to_node);
            }
        }
    }
    std::vector<std::string> parts;
    const CompiledLoss* frames_loss = nullptr;
    for (const CompiledLoss& loss : config.losses) {
        if (std::find(losses_after.begin(), losses_after.end(), loss.node_id) == losses_after.end()) continue;
        if (!loss.target_padded || loss.target_part.empty()) continue;
        if (std::find(parts.begin(), parts.end(), loss.target_part) == parts.end()) parts.push_back(loss.target_part);
        if (!frames_loss) frames_loss = &loss;
    }
    size_t frames = 1;
    if (parts.empty()) {
        refuse(name + " makes frames that no loss compares with the recordings: lead its output, through the "
                   "layers after it, into a loss whose Targets come from the Data Loader's audio pin.",
               errors::Compiler::InvalidConnectivity);
    } else if (parts.size() > 1) {
        refuse(name + " leads into losses that read different parts ('" + parts[0] + "' and '" + parts[1] +
                   "'); its frames can match only one: keep the losses after it on one part.",
               errors::Compiler::InvalidConnectivity);
    } else {
        layer.frames_part = parts.front();
        // The frames' steps as the shape walk has them (the longest
        // recording's; each batch's own come with it at run time). A feature
        // node the sort reaches after the regulator is not known yet: 1 then
        // (only the summary shows it; no check reads this axis).
        for (const auto& link : links) {
            if (link.to_node != frames_loss->node_id || link.to_pin == frames_loss->prediction_pin_id) continue;
            const auto found = pin_shapes.find(link.from_pin);
            if (found != pin_shapes.end() && !found->second.empty()) frames = found->second.front();
        }
    }
    return {frames, features};
}

// A Monotonic Alignment (TOFIX251 251.16a; design tofix251_s16 sections 12,
// 15 and 17): where its Frames come from, its Means' width, the prior loss
// that trains its Means, whether its Durations are read; its output shape.
std::vector<size_t> GraphCompiler::CompileMonotonicAlignment(
    const gui::MLNode& node, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
    const std::unordered_map<int, std::vector<size_t>>& pin_shapes, TrainingConfiguration& config, CompiledLayer& layer) const {
    const std::string name = "Monotonic Alignment '" + node.name + "'";
    const auto refuse = [&](const std::string& words, const std::string& code) {
        AddIssue(config, IssueLevel::Error, words, node.id, node.name, code);
    };
    const auto shape_from = [&](const gui::NodeLink* link) -> const std::vector<size_t>* {
        if (!link) return nullptr;
        const auto found = pin_shapes.find(link->from_pin);
        return found == pin_shapes.end() ? nullptr : &found->second;
    };
    const gui::NodeLink* means = LinkInto(node, 0, links);
    const gui::NodeLink* frames = LinkInto(node, 1, links);

    // Frames: the audio part through a feature node, no layer of the model
    // on the way (A3). An unwired pin is the required-input check's.
    if (frames) {
        const CompiledFieldPin* audio = nullptr;  // the pin of sounds they come from
        bool through_features = false;
        std::queue<const gui::NodeLink*> queue;
        std::unordered_set<int> seen;
        queue.push(frames);
        while (!queue.empty()) {
            const gui::NodeLink* link = queue.front();
            queue.pop();
            const auto sound = std::find_if(config.fields.begin(), config.fields.end(), [&](const CompiledFieldPin& field) {
                return field.type == kSoundType && field.pin_id == link->from_pin;
            });
            if (sound != config.fields.end()) {
                audio = &*sound;
                continue;
            }
            const gui::MLNode* from = FindNodeById(link->from_node, nodes);
            if (!from || !seen.insert(from->id).second || IsModelNode(*from)) continue;
            if (IsAudioFeatureNode(from->type)) through_features = true;
            for (const auto& in : links)
                if (in.to_node == from->id) queue.push(&in);
        }
        if (audio) layer.frames_part = audio->name;
        if (!audio || !through_features) {
            refuse(name + " aligns to the recordings' Mel frames: wire its Frames pin from the Data Loader's audio "
                          "pin, through the Mel node.",
                   errors::Compiler::InvalidConnectivity);
        }
    }

    // Means: one vector per character, as wide as the Mel bins (A4).
    const std::vector<size_t>* mean_shape = shape_from(means);
    const std::vector<size_t>* frame_shape = shape_from(frames);
    size_t characters = 1;
    if (mean_shape && mean_shape->size() == 2) {
        characters = (*mean_shape)[0];
        if (frame_shape && frame_shape->size() == 2 && (*frame_shape)[1] != (*mean_shape)[1]) {
            refuse(name + ": Means has " + std::to_string((*mean_shape)[1]) + " values per character and Frames has " +
                       std::to_string((*frame_shape)[1]) + " Mel bins: give the layer before Means " +
                       std::to_string((*frame_shape)[1]) + " units.",
                   errors::Compiler::TensorShapeMismatch);
        }
    } else if (mean_shape) {
        refuse(name + " needs Means of one vector per character, [batch, characters, features]; it gets [" +
                   ShapeListText(*mean_shape) + "]: wire it after a layer that keeps the characters, such as a "
                   "Time Distributed with as many units as the Mel node has bins.",
               errors::Compiler::TensorShapeMismatch);
    }

    // The prior loss (A5): a Length Regulator of the same Means by these
    // Durations, leading into a loss on the audio part. The aligner sends no
    // gradient, so without it the Means never learn.
    const int durations_pin = node.outputs.empty() ? -1 : node.outputs.front().id;
    const auto leads_to_audio_loss = [&](int from) {
        std::queue<int> queue;
        std::unordered_set<int> seen;
        queue.push(from);
        while (!queue.empty()) {
            const int at = queue.front();
            queue.pop();
            if (!seen.insert(at).second) continue;
            for (const auto& link : links) {
                if (link.from_node != at) continue;
                const auto loss = std::find_if(config.losses.begin(), config.losses.end(),
                                               [&](const CompiledLoss& l) { return l.node_id == link.to_node; });
                if (loss != config.losses.end()) {
                    const CompiledFieldPin* target = config.FieldNamed(loss->target_part);
                    if (link.to_pin == loss->prediction_pin_id && target && target->type == kSoundType) return true;
                    continue;
                }
                queue.push(link.to_node);
            }
        }
        return false;
    };
    if (means) {
        bool trained = false;
        for (const auto& regulator : nodes) {
            if (trained) break;
            if (regulator.type != gui::NodeType::LengthRegulator || regulator.inputs.size() < 2) continue;
            bool same_means = false, these_durations = false;
            for (const auto& link : links) {
                if (link.to_node != regulator.id) continue;
                if (link.to_pin == regulator.inputs[0].id && link.from_pin == means->from_pin) same_means = true;
                if (link.to_pin == regulator.inputs[1].id && link.from_pin == durations_pin) these_durations = true;
            }
            trained = same_means && these_durations && leads_to_audio_loss(regulator.id);
        }
        if (!trained) {
            refuse(name + " learns from its Means, and no loss trains them: add a Length Regulator from the same "
                          "Means and these Durations into an MSE Loss whose Targets are the Data Loader's audio pin.",
                   errors::Compiler::InvalidConnectivity);
        }
    }

    return {characters};
}

void GraphCompiler::CompilePitch(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                 const gui::MLNode* field_node, TrainingConfiguration& config) const {
    const gui::MLNode* first = nullptr;
    // Off the training path nothing reads it, and nothing is measured.
    const auto used = [&config](const gui::MLNode& node) {
        const auto& planned = config.graph_plan.nodes;
        return std::any_of(planned.begin(), planned.end(),
                           [&node](const CompiledGraphNode& n) { return n.node_id == node.id; });
    };
    for (const gui::MLNode& node : nodes) {
        if (node.type != gui::NodeType::Pitch || node.outputs.size() < 2 || !used(node)) continue;
        const std::string name = "Pitch '" + node.name + "'";
        const auto issue = [&](IssueLevel level, const std::string& words, const std::string& code) {
            AddIssue(config, level, words, node.id, node.name, code);
        };
        if (first) {
            issue(IssueLevel::Error, "'" + first->name + "' and '" + node.name + "' both measure pitch: keep one.",
                  errors::Compiler::InvalidConnectivity);
            continue;
        }
        first = &node;

        // An unwired pin is the required-input check's.
        const gui::NodeLink* waveform = PastRecordingSteps(LinkInto(node, 0, links), nodes, links);
        const auto read_from = std::find_if(config.fields.begin(), config.fields.end(), [&](const CompiledFieldPin& field) {
            return field_node && waveform && field.type == kSoundType && field.pin_id == waveform->from_pin;
        });
        const bool on_audio = read_from != config.fields.end();
        const std::string audio = on_audio ? read_from->name : std::string();
        const int audio_pin = on_audio ? read_from->pin_id : -1;
        const auto of_pin = config.loader_pins.sounds.find(audio);
        const bool of_table = of_pin != config.loader_pins.sounds.end();
        if (waveform && !on_audio)
            issue(IssueLevel::Error, name + " measures the recordings: wire it from the Data Loader's audio pin.",
                  errors::Compiler::InvalidConnectivity);
        const auto feature = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& other) {
            if (of_table) return other.id == of_pin->second.features.feature_node_id;
            return on_audio && IsAudioFeatureNode(other.type) && ComesFromPin(LinkInto(other, 0, links), audio_pin, links);
        });
        if (on_audio && feature == nodes.end())
            issue(IssueLevel::Error,
                  name + " needs a Mel Spectrogram on the same audio pin: it measures one pitch per Mel frame.",
                  errors::Compiler::InvalidConnectivity);
        // Its frames start with the clip and are set in milliseconds: a pitch
        // measured on a Mel's frames would lie beside them.
        const bool kaldi = feature != nodes.end() && feature->type == gui::NodeType::KaldiFilterbank;
        if (kaldi)
            issue(IssueLevel::Error,
                  name + " is measured on the frames of a Mel Spectrogram, and '" + feature->name +
                      "' places its frames otherwise: use a Mel Spectrogram there, or delete the Pitch.",
                  errors::Compiler::InvalidConnectivity);

        AudioPitchConfig pitch;
        const auto clips = GraphAudioClipsOf(config.dataset_name);
        const int sample_rate = clips ? clips->sample_rate : of_table && of_pin->second.shortest > 0 ? of_pin->second.features.spec.sample_rate : 0;
        if (const std::string error = ReadPitchNode(node, pitch); !error.empty()) {
            issue(IssueLevel::Error, name + ": " + error, errors::Compiler::InvalidParameter);
        } else if (!(pitch.spec.f_min >= 1.0f) || !(pitch.spec.f_max > pitch.spec.f_min) ||
                   (sample_rate > 0 && 4.0 * pitch.spec.f_max > sample_rate)) {
            issue(IssueLevel::Error,
                  name + ": the lowest pitch must be at least 1 Hz and below the highest" +
                      (sample_rate > 0 ? ", and the highest at most " + std::to_string(sample_rate / 4) + " Hz for recordings at " +
                                             std::to_string(sample_rate) + " Hz."
                                       : std::string(".")),
                  errors::Compiler::InvalidParameter);
        }

        // Frame by frame the recordings' pitch may only be averaged: Speak has
        // no recording, and a layer that read it would lean on its own target.
        bool read[2] = {false, false};
        for (const auto& link : links) {
            if (link.from_node != node.id) continue;
            const size_t output = link.from_pin == node.outputs[0].id ? 0 : 1;
            const gui::MLNode* reader = FindNodeById(link.to_node, nodes);
            if (!reader) continue;
            // Which of its two inputs takes which output: CompileDurationAverage.
            if (reader->type == gui::NodeType::DurationAverage && reader->inputs.size() > 1 &&
                (link.to_pin == reader->inputs[0].id || link.to_pin == reader->inputs[1].id)) {
                read[output] = true;
                continue;
            }
            AddIssue(config, IssueLevel::Error,
                     "'" + reader->name + "' reads the recordings' pitch frame by frame, and Speak has no recording: "
                     "average it per character with a Duration Average first.",
                     reader->id, reader->name, errors::Compiler::InvalidConnectivity);
        }

        if (!on_audio || kaldi) continue;
        config.audio_preprocessing.pitch = pitch;
        if (of_table) of_pin->second.features.pitch = pitch;
        for (size_t i = 0; i < 2; ++i) {
            CompiledFieldPin field;
            field.name = i == 0 ? kSpeechPitchField : kSpeechVoicedField;
            if (config.FieldNamed(field.name))
                issue(IssueLevel::Error,
                      name + " gives a part named '" + field.name + "', and a pin of the Data Loader has that name too: rename the pin.",
                      errors::Compiler::InvalidConnectivity);
            field.pin_id = node.outputs[i].id;
            field.role = read[i] ? FieldRole::Input : FieldRole::Unwired;
            field.lengths_padded = true;
            field.dtype = DataType::Float32;
            field.node_id = node.id;
            field.made_of = audio;
            config.fields.push_back(std::move(field));
        }

        const CompiledFieldPin* speaker = config.FieldOfType(kCategoryType);
        const bool speaker_wired = speaker && std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                                       return link.from_pin == speaker->pin_id;
                                   });
        const AudioManifest* manifest = clips ? clips->manifest.get() : nullptr;
        const bool several_speakers =
            (manifest && std::any_of(manifest->rows.begin(), manifest->rows.end(),
                                     [&](const AudioManifestRow& row) { return row.speaker != manifest->rows.front().speaker; })) ||
            (of_table && speaker && HasSeveralValues(config, speaker->name));
        if (pitch.per_speaker && !speaker_wired && several_speakers)
            issue(IssueLevel::Warning,
                  name + " is normalized per speaker, and the model cannot tell a high voice from a low one: wire the "
                         "speaker pin, or choose Whole set.",
                  errors::Compiler::InvalidConnectivity);
    }
}

std::vector<size_t> GraphCompiler::CompileDurationAverage(
    const gui::MLNode& node, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
    const std::unordered_map<int, std::vector<size_t>>& pin_shapes, TrainingConfiguration& config) const {
    const std::string name = "Duration Average '" + node.name + "'";
    const auto refuse = [&](const std::string& words, const std::string& code) {
        AddIssue(config, IssueLevel::Error, words, node.id, node.name, code);
    };
    const auto shape_from = [&](const gui::NodeLink* link) -> const std::vector<size_t>* {
        if (!link) return nullptr;
        const auto found = pin_shapes.find(link->from_pin);
        return found == pin_shapes.end() ? nullptr : &found->second;
    };
    const auto from_pitch = [&](const gui::NodeLink& link, size_t output) {
        const gui::MLNode* from = FindNodeById(link.from_node, nodes);
        return from && from->type == gui::NodeType::Pitch && from->outputs.size() > output &&
               from->outputs[output].id == link.from_pin;
    };
    const gui::NodeLink* values = LinkInto(node, 0, links);
    const gui::NodeLink* weights = LinkInto(node, 1, links);
    const gui::NodeLink* durations = LinkInto(node, 2, links);
    const gui::NodeLink* predicted = LinkInto(node, 3, links);

    // Values and Weights: unwired Values are the required-input check's.
    if (values && !from_pitch(*values, 0))
        refuse(name + " passes no gradient: wire Values from the Pitch node.", errors::Compiler::InvalidConnectivity);
    if (weights && !from_pitch(*weights, 1)) {
        refuse(name + ": Weights says how much each frame counts: wire it from the Pitch node's Voiced output.",
               errors::Compiler::InvalidConnectivity);
    } else if (values && !weights) {
        AddIssue(config, IssueLevel::Warning,
                 name + " counts unvoiced frames as average pitch: wire Voiced to Weights.", node.id, node.name,
                 errors::Compiler::InvalidConnectivity);
    }

    // The Durations and Predicted, both of the Data Loader's text.
    const CompiledFieldPin* text = config.FieldOfType(kTextType);
    size_t characters = 1;
    const std::vector<size_t>* counts = shape_from(durations);
    if (counts && !counts->empty()) characters = counts->front();
    if (!durations) {
        refuse(name + " has nothing on its Durations pin: wire a pin of number lists of the Data Loader, one number a "
                   "character, or a Monotonic Alignment node's Durations output.",
               errors::Compiler::InvalidConnectivity);
    } else if (!DurationsOfTheText(*durations, nodes, links, config) ||
               (counts && !counts->empty() && counts->size() != 1)) {
        refuse(name + " needs Durations of one whole number of frames per character: wire a pin of number lists of the "
                   "Data Loader, or a Monotonic Alignment node's Durations output.",
               errors::Compiler::InvalidConnectivity);
    } else if (predicted && !ComesFromPin(predicted, text ? text->pin_id : -1, links)) {
        refuse(name + ": its Durations and its Predicted come from different texts: both must come from the Data "
                   "Loader's text pin.",
               errors::Compiler::InvalidConnectivity);
    }
    if (!predicted) {
        AddIssue(config, IssueLevel::Warning,
                 name + " has no Predicted: the model trains, and Speak cannot run it. Wire a pitch head to Predicted to "
                        "make it speak.",
                 node.id, node.name, errors::Compiler::InvalidConnectivity);
        return {characters, 1};
    }
    const std::vector<size_t>* head = shape_from(predicted);
    if (head && !head->empty() &&
        !((!counts || counts->empty() || head->front() == characters) &&
          (head->size() == 1 || (head->size() == 2 && head->back() == 1)))) {
        refuse(name + " needs Predicted of one value per character, [batch, characters] or [batch, characters, 1]; it "
                   "gets [" + ShapeListText(*head) + "]: use a Time Distributed head with 1 unit.",
               errors::Compiler::TensorShapeMismatch);
    }
    // Speak plays what the head says: a loss must teach it this average.
    if (std::none_of(config.losses.begin(), config.losses.end(), [&](const CompiledLoss& loss) {
            return loss.target_made_by.node_id == node.id &&
                   std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                       return link.to_pin == loss.prediction_pin_id && link.from_pin == predicted->from_pin;
                   });
        }))
        refuse(name + ": nothing trains its Predicted pitch. Add an MSE Loss whose Targets are this node's output.",
               errors::Compiler::InvalidConnectivity);
    return {characters, 1};
}

void GraphCompiler::BindMadeLossTargets(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                        TrainingConfiguration& config) const {
    const CompiledFieldPin* text = config.FieldOfType(kTextType);
    for (CompiledLoss& loss : config.losses) {
        const gui::MLNode* loss_node = FindNodeById(loss.node_id, nodes);
        const gui::NodePin* targets = loss_node ? LossTargetsPin(*loss_node) : nullptr;
        // Which rows are the same is no target the model makes (CheckMatchingPairs).
        if (!targets || LossComparesPairs(loss_node->type)) continue;
        for (const auto& link : links) {
            if (link.to_node != loss.node_id || link.to_pin != targets->id) continue;
            const gui::MLNode* from = FindNodeById(link.from_node, nodes);
            if (!from) continue;
            if (from->type == gui::NodeType::MonotonicAlignment)
                loss.target_made_by = {from->id, link.from_pin, kSpeechDurationsField, text ? text->name : kSpeechTextField};
            else if (from->type == gui::NodeType::DurationAverage)
                loss.target_made_by = {from->id, link.from_pin, kSpeechPitchField, text ? text->name : kSpeechTextField};
        }
        if (!loss.target_made_by) {
            // Any other node of the model behind the targets (a second
            // encoder's output) is no target a run can give the loss
            // (TOFIX222): with a set of named parts nothing else says so.
            const gui::MLNode* maker = nullptr;
            if (config.HasFields() && loss.target_part.empty() && !IsMetricLearningLossType(loss_node->type)) {
                std::queue<int> pins;
                std::unordered_set<int> seen;
                pins.push(targets->id);
                while (!pins.empty() && !maker) {
                    const int pin = pins.front();
                    pins.pop();
                    for (const auto& link : links) {
                        if (link.to_pin != pin || !seen.insert(link.from_node).second) continue;
                        const gui::MLNode* from = FindNodeById(link.from_node, nodes);
                        if (!from) continue;
                        if (IsModelNode(*from)) {
                            maker = from;
                            break;
                        }
                        for (const auto& input : from->inputs) pins.push(input.id);
                    }
                }
            }
            if (maker)
                AddIssue(config, IssueLevel::Error,
                         "'" + loss_node->name + "' takes its Targets from '" + maker->name +
                             "', a node of the model, which a run cannot give it as a target. Wire them from the Data "
                             "Loader's pins, a Monotonic Alignment's Durations or a Duration Average",
                         loss_node->id, loss_node->name, errors::Compiler::InvalidConnectivity);
            continue;
        }
        const std::string& part = loss.target_made_by.part;
        // Made targets are padded with 0 after each row's characters
        // (251.16a commit 3): the loss reads each row's length, as one on the
        // durations part does (the padded-target check of
        // CompileFieldBinding, in its words).
        loss.target_padded = true;
        const auto reduction = loss_node->parameters.find("reduction");
        const bool per_step = reduction != loss_node->parameters.end() && reduction->second == "none";
        if (!LossReadsTargetLengths(loss_node->type)) {
            AddIssue(config, IssueLevel::Error,
                     "'" + loss_node->name +
                         "' reads every position of its targets, and the " + part + " target is padded after each "
                         "row's text. Losses that read each row's length: MSE, L1, Smooth L1 and Huber Loss",
                     loss_node->id, loss_node->name, errors::Compiler::InvalidConnectivity);
        } else if (per_step) {
            AddIssue(config, IssueLevel::Error,
                     "Reduction none gives a value per step; training needs one number: choose mean or sum",
                     loss_node->id, loss_node->name, errors::Compiler::InvalidParameter);
        }
        // The copy rule for a made target (ruling Q12's idea): a prediction
        // made from the node that makes its target would learn to copy it.
        bool copies = false;
        for (const auto& link : links) {
            if (link.to_node != loss.node_id || link.to_pin != loss.prediction_pin_id) continue;
            copies = copies || link.from_node == loss.target_made_by.node_id ||
                     CollectAncestorNodeIds(link.from_node, links).count(loss.target_made_by.node_id) > 0;
        }
        if (!copies) continue;
        AddIssue(config, IssueLevel::Error,
                 "'" + loss_node->name + " \xC2\xB7 " + part + "' reads the " + part + " as its target, and its "
                 "prediction is made from the " + part + ": a model that reads its own target learns to copy it",
                 loss_node->id, loss_node->name, errors::Compiler::InvalidConnectivity);
    }
}

} // namespace cyxwiz
