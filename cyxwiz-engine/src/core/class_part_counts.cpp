#include "class_part_counts.h"

#include "arrow_dataset.h"
#include "audio_manifest.h"
#include "graph_compiler.h"
#include "graph_compiler_dataset_hooks.h"
#include "image_batchers.h"
#include "label_policy.h"
#include "parquet_arrow_batcher.h"
#include "parquet_backed_dataset.h"
#include "sample_split.h"
#include "split_partitioning.h"
#include "training_batcher_setup.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace cyxwiz {

namespace {

// More different labels than this are an id or a measurement, not classes.
constexpr size_t kMostClasses = 65536;

std::string NotLoaded(const TrainingConfiguration& config) {
    return "'" + config.dataset_name + "' is not loaded (open the Data Input and click Apply)";
}

// The split of a table's batches (training_batcher_setup.cpp).
SampleSplitSettings TableSplitOf(const TrainingConfiguration& config) {
    return {config.train_ratio,
            config.val_ratio,
            config.test_ratio,
            config.stratified,
            static_cast<uint32_t>(std::max(0, config.split_seed)),
            config.dataset_roles.policy.shuffle,
            config.dataset_roles.policy.whole_classes};
}

// Whole classes apart: the classes with a row the training reads (a folder
// whose every file is unusable is in no part).
void CountWholeClasses(const TrainingConfiguration& config, ClassPartCounts& counts) {
    if (config.dataset_roles.policy.whole_classes)
        counts.classes = counts.classes_in[0] + counts.classes_in[1] + counts.classes_in[2];
}

ClassPartCounts CountRecordings(const TrainingConfiguration& config, const AudioManifest& manifest) {
    ClassPartCounts counts;
    counts.recordings = true;
    counts.classes = manifest.class_names.size();
    const std::vector<int> labels = manifest.Labels();
    const SampleSplitParts parts = SplitSamples(manifest.UsableRows(), labels, AudioTrainingSplit(config), manifest.Groups());
    const std::vector<size_t>* by_part[3] = {&parts.train, &parts.val, &parts.test};
    for (size_t p = 0; p < 3; ++p) {
        std::vector<bool> seen(counts.classes, false);
        for (const size_t row : *by_part[p])
            if (labels[row] >= 0 && static_cast<size_t>(labels[row]) < seen.size()) seen[static_cast<size_t>(labels[row])] = true;
        counts.rows[p] = by_part[p]->size();
        counts.classes_in[p] = static_cast<size_t>(std::count(seen.begin(), seen.end(), true));
    }
    CountWholeClasses(config, counts);
    counts.known = counts.classes > 0;
    if (!counts.known) counts.reason = "its recordings have no labels";
    return counts;
}

ClassPartCounts CountImages(const TrainingConfiguration& config) {
    ClassPartCounts counts;
    const auto images = GraphImageSplit(config.dataset_name, ImageSplitOf(config), config.excluded_files);
    if (!images || !images->known) {
        counts.reason = images && !images->reason.empty() ? images->reason : NotLoaded(config);
        return counts;
    }
    counts.classes = images->class_names.size();
    for (size_t c = 0; c < images->per_class.size() && c < counts.classes; ++c)
        for (size_t p = 0; p < 3; ++p) counts.classes_in[p] += images->per_class[c][p] > 0 ? 1 : 0;
    for (size_t p = 0; p < 3; ++p) counts.rows[p] = images->parts[p];
    CountWholeClasses(config, counts);
    counts.known = counts.classes > 0;
    if (!counts.known) counts.reason = "its images have no labels";
    return counts;
}

// A table's label column, in memory or on disk (a row group at a time).
ClassPartCounts CountTable(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& arrow,
                           const std::shared_ptr<ParquetBackedDataset>& parquet, const std::string& label) {
    ClassPartCounts counts;
    const SampleSplitSettings split = TableSplitOf(config);
    LabelPass pass(LabelMode::ClassIndex, label, kMostClasses);
    if (arrow) {
        const auto column = arrow->GetArrowTable()->GetColumnByName(label);
        if (!column) throw std::runtime_error("it has no column '" + label + "'");
        pass.Add(*column);
        if (split.whole_classes) {
            const auto ids = WholeClassIdsOfColumn(arrow->GetArrowTable(), label);
            if (!ids.ok()) throw std::runtime_error(ids.status().message());
            const auto parts = AssignGroupedSplitPartitions(std::vector<int64_t>(ids->begin(), ids->end()), split.train,
                                                            split.val, split.test, split.shuffle, split.seed);
            for (size_t p = 0; p < 3; ++p) {
                counts.rows[p] = parts.rows[p];
                counts.classes_in[p] = parts.groups[p];
            }
        }
    } else {
        const auto schema = parquet->GetSchema();
        if (!schema || schema->GetFieldIndex(label) < 0) throw std::runtime_error("it has no column '" + label + "'");
        for (int g = 0; g < parquet->GetNumRowGroups(); ++g) {
            const auto column = parquet->ReadRowGroupColumn(g, label);
            if (!column) throw std::runtime_error("its label column '" + label + "' could not be read");
            pass.Add(*column);
        }
        if (split.whole_classes) {
            std::string error;
            const auto parts = BuildParquetRowSplit(*parquet, label, std::array<double, 3>{split.train, split.val, split.test},
                                                    split.shuffle, split.seed, error, false, true);
            if (!parts) throw std::runtime_error(error);
            for (size_t p = 0; p < 3; ++p) {
                counts.rows[p] = parts->counts[p];
                counts.classes_in[p] = parts->classes[p];
            }
        }
    }
    const LabelClassSummary summary = pass.Summary();
    if (summary.fraction)
        throw std::runtime_error("its label column '" + label + "' holds fractions, which are no classes");
    if (summary.more)
        throw std::runtime_error("its label column '" + label + "' holds more than " + std::to_string(kMostClasses) +
                                 " different values: an id or a measurement, not classes");
    counts.classes = summary.distinct;
    counts.known = counts.classes > 0;
    if (!counts.known) counts.reason = "its label column '" + label + "' is empty";
    return counts;
}

// The live compile runs at every edit: a table's columns are read once per
// loaded table, columns and split. `count` may throw the reason, which `refused`
// makes the counts of. Nothing when the table is not loaded.
template <typename Counts, typename Count, typename Refused>
std::optional<Counts> KeptForTable(const TrainingConfiguration& config, const std::string& label, const std::string& group, Count count, Refused refused) {
    const auto arrow = GraphArrowDataset(config.dataset_name);
    const auto parquet = GraphParquetDataset(config.dataset_name);
    const bool in_memory = arrow && arrow->GetArrowTable();
    if (!in_memory && !parquet) return std::nullopt;
    const std::shared_ptr<const void> identity = GraphTableIdentity(config.dataset_name);
    struct Kept {
        std::weak_ptr<const void> table;
        Counts counts;
    };
    using Key = std::tuple<const void*, std::string, std::string, float, float, float, uint32_t, bool, bool>;
    static std::mutex mutex;
    static std::map<Key, Kept> kept;
    const SampleSplitSettings split = TableSplitOf(config);
    const Key key{identity.get(), label,      group,         split.train,        split.val,
                  split.test,     split.seed, split.shuffle, split.whole_classes};
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = kept.find(key);
        if (found != kept.end() && found->second.table.lock() == identity) return found->second.counts;
    }
    Counts counts;
    try {
        counts = count(in_memory ? arrow : nullptr, parquet);
    } catch (const std::exception& e) {
        counts = refused(e.what());
    }
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = kept.begin(); it != kept.end();) it = it->second.table.expired() ? kept.erase(it) : std::next(it);
    kept[key] = Kept{identity, counts};
    return counts;
}

ClassPartCounts KeptTableCounts(const TrainingConfiguration& config, const std::string& label) {
    const auto refused = [&](std::string reason) {
        ClassPartCounts counts;
        counts.reason = std::move(reason);
        return counts;
    };
    const auto counts = KeptForTable<ClassPartCounts>(
        config, label, {}, [&](const auto& arrow, const auto& parquet) { return CountTable(config, arrow, parquet, label); }, refused);
    return counts ? *counts : refused(NotLoaded(config));
}

GroupPartCounts CountTableGroups(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& arrow,
                                 const std::shared_ptr<ParquetBackedDataset>& parquet, const std::string& label, const std::string& group) {
    GroupPartCounts counts;
    const auto schema = arrow ? arrow->GetSchema() : parquet->GetSchema();
    if (schema && schema->GetFieldIndex(kSplitPartitionColumn) >= 0) return counts;
    const SampleSplitSettings split = TableSplitOf(config);
    if (split.whole_classes) {
        if (arrow) {
            const auto made = AddSplitPartitionColumn(arrow->GetArrowTable(), SharedSplitOptions(config, label, "Data Split", schema));
            if (!made.ok()) throw std::runtime_error(made.status().message());
        } else if (const std::string apart = GroupsAcrossClasses(*parquet, label, group); !apart.empty()) {
            throw std::runtime_error(apart);
        }
        counts.known = true;
        return counts;
    }
    if (arrow) {
        const auto made = GroupedSplitOfColumn(*arrow->GetArrowTable(), group, split.train, split.val, split.test, split.shuffle, split.seed);
        if (!made.ok()) throw std::runtime_error(made.status().message());
        if (std::string refusal = GroupsRefusal(group, made->group_count, made->asked); !refusal.empty() && !made->partitions.empty())
            throw std::runtime_error(refusal);
        counts.groups = made->group_count;
        for (size_t p = 0; p < 3; ++p) counts.rows[p] = made->rows[p];
    } else {
        std::string error;
        const auto made = BuildParquetGroupSplit(*parquet, group, std::array<double, 3>{split.train, split.val, split.test}, split.shuffle, split.seed, error);
        if (!made) throw std::runtime_error(error);
        for (size_t p = 0; p < 3; ++p) {
            counts.rows[p] = made->counts[p];
            counts.groups += made->classes[p];
        }
    }
    counts.known = counts.groups > 0;
    return counts;
}

}  // namespace

ClassPartCounts CountClassParts(const TrainingConfiguration& config, bool steps_first) {
    ClassPartCounts counts;
    if (config.dataset_name.empty()) {
        counts.reason = "no data is loaded";
    } else if (config.preprocessing_domain == PreprocessingDomain::Audio ||
               GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Audio)) {
        const auto clips = GraphAudioClipsOf(config.dataset_name);
        if (clips && clips->manifest) counts = CountRecordings(config, *clips->manifest);
        else counts.reason = NotLoaded(config);
        counts.recordings = true;
    } else if (GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Image)) {
        counts = CountImages(config);
    } else if (GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Sparse) ||
               GraphDatasetIsKind(config.dataset_name, GraphDatasetKind::Text)) {
        counts.reason = "'" + config.dataset_name + "' is not a table, images or recordings";
    } else if (steps_first) {
        counts.reason = "a step before the Data Split changes its rows, so they are known only when the run starts";
    } else if (config.target.primary_column.empty()) {
        counts.reason = "no label column is set";
    } else {
        counts = KeptTableCounts(config, config.target.primary_column);
    }
    counts.whole_classes = config.dataset_roles.policy.whole_classes;
    return counts;
}

GroupPartCounts CountGroupParts(const TrainingConfiguration& config) {
    const auto& policy = config.dataset_roles.policy;
    if (policy.group_column.empty() || config.dataset_name.empty()) return {};
    // Whole classes without a label are refused on their own (CompileWholeClasses).
    const std::string label = policy.whole_classes ? config.target.primary_column : std::string();
    if (policy.whole_classes && label.empty()) return {};
    const auto counts = KeptForTable<GroupPartCounts>(
        config, label, policy.group_column,
        [&](const auto& arrow, const auto& parquet) { return CountTableGroups(config, arrow, parquet, label, policy.group_column); },
        [](std::string problem) {
            GroupPartCounts refused;
            refused.problem = std::move(problem);
            return refused;
        });
    return counts.value_or(GroupPartCounts{});
}

ClassWords ClassWordsFor(bool recordings) {
    return recordings ? ClassWords{"person", "people", "No one", "heard", "recordings"}
                      : ClassWords{"class", "classes", "No class", "saw", "rows"};
}

bool OverRecordings(const TrainingConfiguration& config) {
    return config.class_parts ? config.class_parts->recordings
                              : config.preprocessing_domain == PreprocessingDomain::Audio;
}

std::string WholeClassPartsText(const ClassPartCounts& counts) {
    const ClassWords words = ClassWordsFor(counts.recordings);
    return std::to_string(counts.classes) + " " + (counts.classes == 1 ? words.one : words.many) + ": " +
           std::to_string(counts.classes_in[0]) + " in Train, " + std::to_string(counts.classes_in[1]) +
           " in Validation, " + std::to_string(counts.classes_in[2]) + " in Test. " + words.none +
           " is in two parts, so the scores are about " + words.many + " the model never " + words.met + ".";
}

}  // namespace cyxwiz
