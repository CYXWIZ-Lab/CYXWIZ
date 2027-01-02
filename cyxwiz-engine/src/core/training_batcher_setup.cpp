#include "training_batcher_setup.h"
#include "training_executor.h"

#include "arrow_dataset.h"
#include "data_budget.h"
#include "label_column_resolver.h"
#include "label_vocabulary.h"
#include "model_builder.h"
#include "classification_decision.h"
#include "prefetch_batcher.h"
#include "split_partitioning.h"
#include "split_row_order.h"
#include "sequence_length_readers.h"
#include "text_token_metadata.h"
#include "worker_defaults.h"

#include <spdlog/spdlog.h>

#include <arrow/array.h>
#include <arrow/table.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>
#include <vector>

namespace cyxwiz {

namespace {

void ApplyPrefetchWrappers(TrainingBatcherSet& result,
                           const TrainingConfiguration& config,
                           const char* dataset_kind) {
    if (config.prefetch_factor <= 0) {
        return;
    }

    const size_t queue_depth = static_cast<size_t>(config.prefetch_factor);
    if (result.train) {
        result.prefetch_train = std::make_unique<PrefetchBatcher>(
            *result.train, queue_depth, std::string(dataset_kind) + " train");
        result.train = result.prefetch_train.get();
    }
    if (result.val) {
        result.prefetch_val = std::make_unique<PrefetchBatcher>(
            *result.val, queue_depth, std::string(dataset_kind) + " validation");
        result.val = result.prefetch_val.get();
    }
    if (result.test) {
        result.prefetch_test = std::make_unique<PrefetchBatcher>(
            *result.test, queue_depth, std::string(dataset_kind) + " test");
        result.test = result.prefetch_test.get();
    }

    spdlog::info("TrainingExecutor: enabled {} async batch prefetch "
                 "(prefetch_factor={}, train={}, val={}, test={})",
                 dataset_kind,
                 config.prefetch_factor,
                 result.prefetch_train ? "yes" : "no",
                 result.prefetch_val ? "yes" : "no",
                 result.prefetch_test ? "yes" : "no");
}

std::string LowerAscii(std::string value) {
    for (char& c : value) {
        c = static_cast<char>(
            std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

std::string TrimAscii(const std::string& value) {
    const auto begin = std::find_if_not(
        value.begin(), value.end(),
        [](unsigned char c) { return std::isspace(c) != 0; });
    const auto end = std::find_if_not(
        value.rbegin(), value.rend(),
        [](unsigned char c) { return std::isspace(c) != 0; }).base();
    return begin < end ? std::string(begin, end) : std::string{};
}

// The split of every table that is not a time series: the shared split rule
// (split_partitioning.h, TOFIX178 S0-g1) marks each row's partition over the
// run's three shares, with or without a Data Split (without one: the default
// shares, shuffled). The split's own Shuffle (SplitPolicy::shuffle, the Data
// Split's setting) decides between a seeded draw, like scikit-learn's
// train_test_split, and contiguous slices in file order with the rule's
// largest-remainder counts; stratified, each class by itself (a continuous
// target: each of its quantile bins, owner Q19; a time-to-event target: each
// value of its event column, owner D7). The Data
// Loader's shuffle orders the batches and has no say in the split (it once
// had: with it off, or without a Data Split, validation was the last rows of
// the file, one class of a file sorted by class; TRN-11). A time series is cut
// in time order by its own split's marks.
// The column a stratified split keeps each part's shares of, when it is not
// the label (owner D7, TOFIX272): a time-to-event target's event column, so
// every part keeps the table's share of events. Empty: the label (a
// continuous one by its quantile bins).
std::string SplitStrataColumn(const TrainingConfiguration& config) {
    return UsesTimeToEventTargets(config) ? config.target.event_column : std::string();
}

}  // namespace

SplitPartitionOptions SharedSplitOptions(const TrainingConfiguration& config, const std::string& label_column,
                                         const char* log_context, const std::shared_ptr<arrow::Schema>& schema) {
    SplitPartitionOptions options{label_column,
                                 config.train_ratio,
                                 config.val_ratio,
                                 config.test_ratio,
                                 config.dataset_roles.policy.shuffle,
                                 static_cast<uint32_t>(std::max(0, config.split_seed)),
                                 config.stratified,
                                 log_context,
                                 UsesContinuousTargetMetrics(config),
                                 SplitStrataColumn(config),
                                 config.dataset_roles.policy.whole_classes,
                                 /*missing_is_group=*/false,
                                 config.dataset_roles.policy.group_column};
    if (config.target.origin == TargetOrigin::Input) {
        // No loss reads the label: its shares as it is stored, an empty cell a
        // share of its own.
        const auto label = schema && !label_column.empty() ? schema->GetFieldByName(label_column) : nullptr;
        options.stratified = options.stratified && label;
        options.quantile_bins = label && arrow::is_floating(label->type()->id());
        options.missing_is_group = true;
    }
    return options;
}

void RequireMarksKeepGroups(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table) {
    const auto& roles = config.dataset_roles;
    if (roles.policy.group_column.empty() || roles.dev.IsSupplied() || roles.test.IsSupplied()) return;
    if (const auto kept = MarksKeepGroups(*table, roles.policy.group_column, PartitionValues(table)); !kept.ok()) throw std::runtime_error(kept.message());
}

namespace {

// A class label goes through the policy; so does a binary loss's label, text
// or number (TOFIX242 2.7d): its number targets are checked, and kept as
// they are when they are 0..1 (RunLabelPolicy then gives none).
bool NeedsLabelPolicy(LabelMode mode, const arrow::DataType&) {
    return mode == LabelMode::ClassIndex || mode == LabelMode::Binary;
}

// The Embedding against the token vocabulary (CheckTokenVocabulary), before
// the first step.
void RequireTokenVocabulary(const TrainingConfiguration& config, const std::shared_ptr<arrow::Schema>& schema) {
    const TokenVocabularyCheck check = CheckTokenVocabulary(config, schema);
    if (!check.refusal.empty()) throw std::runtime_error(check.refusal);
    if (!check.warning.empty()) spdlog::warn("TrainingExecutor: {}", check.warning);
}

void LogLabelPolicy(const LabelPolicy& policy) {
    // An image or audio set has no label column: its classes are its folder
    // names (or its labels file's classes).
    const std::string source = policy.column.empty() ? std::string("the dataset's classes (folder names or labels file)")
                                                     : "label column '" + policy.column + "'";
    if (policy.classes.empty()) {
        spdlog::info("TrainingExecutor: {} holds class numbers, kept as they are", source);
    } else {
        std::string names;
        for (size_t c = 0; c < policy.classes.size() && c < 8; ++c)
            names += (c ? ", " : "") + policy.classes[c];
        spdlog::info("TrainingExecutor: {}: {} classes from the Train rows, numbered {}: {}{}",
                     source, policy.classes.size(),
                     policy.text_classes.empty() ? "in number order" : "in sorted order", names,
                     policy.classes.size() > 8 ? ", ..." : "");
    }
    for (const auto& warning : policy.warnings) spdlog::warn("TrainingExecutor: {}", warning);
}

// class_weight=balanced from the policy's Train counts: n / (K x n_c) for
// each of the K class outputs (scikit-learn's "balanced"). Throws when a
// class has no Train rows (its weight would be infinite) or the outputs are
// not classes.
std::vector<float> BalancedClassWeights(const LabelPolicy& policy) {
    const auto refuse = [](const std::string& why) {
        throw std::runtime_error("class_weight=balanced cannot be computed: " + why +
                                 ". Set the loss's class weight to none, or give manual weights.");
    };
    if (policy.mode != LabelMode::ClassIndex || policy.num_classes == 0)
        refuse("the model's outputs are not classes (pair or triplet class ids only group rows)");
    const size_t classes = policy.num_classes;
    const auto name_of = [&policy](size_t c) {
        return c < policy.classes.size() ? "'" + policy.classes[c] + "'" : std::to_string(c);
    };
    uint64_t total = 0;
    std::string missing;
    size_t missing_count = 0;
    for (size_t c = 0; c < classes; ++c) {
        const uint64_t rows = c < policy.train_counts.size() ? policy.train_counts[c] : 0;
        total += rows;
        if (rows == 0 && missing_count++ < 5) missing += (missing.empty() ? "" : ", ") + name_of(c);
    }
    if (missing_count > 0)
        refuse("the Train part has no rows of class " + missing + (missing_count > 5 ? " and others" : "") +
               ", so its weight would be infinite");
    std::vector<float> weights(classes);
    std::string counts, shown;
    for (size_t c = 0; c < classes; ++c) {
        weights[c] = static_cast<float>(static_cast<double>(total) /
                                        (static_cast<double>(classes) * static_cast<double>(policy.train_counts[c])));
        counts += (c ? ", " : "") + name_of(c) + ":" + std::to_string(policy.train_counts[c]);
        shown += fmt::format("{}{:.8g}", c ? ", " : "", weights[c]);
    }
    spdlog::info("TrainingExecutor: balanced CrossEntropy class weights from the Train part's counts [{}] -> [{}]",
                 counts, shown);
    return weights;
}

// The run's label policy over a file's label column, a row group at a time:
// the rows of `split`'s Train bucket (every row without a split) make it,
// its Validation and Test buckets are checked against it.
std::shared_ptr<const LabelPolicy> ParquetLabelPolicy(const TrainingConfiguration& config,
                                                      const ParquetBackedDataset& dataset,
                                                      const std::string& label_column,
                                                      const ParquetRowSplit* split) {
    const LabelMode mode = RunLabelMode(config);
    const auto schema = dataset.GetSchema();
    const int position = schema && !label_column.empty() ? schema->GetFieldIndex(label_column) : -1;
    if (mode == LabelMode::None || position < 0 || !NeedsLabelPolicy(mode, *schema->field(position)->type()))
        return nullptr;
    LabelPass pass(mode, label_column, RunClassOutputs(config), config.dataset_roles.policy.whole_classes);
    for (int g = 0; g < dataset.GetNumRowGroups(); ++g) {
        const auto column = dataset.ReadRowGroupColumn(g, label_column);
        if (!column) throw std::runtime_error("label column '" + label_column + "' could not be read");
        const int8_t* parts = nullptr;
        if (split) {
            const size_t offset = static_cast<size_t>(split->group_offset[static_cast<size_t>(g)]);
            if (offset + static_cast<size_t>(column->length()) > split->bucket.size())
                throw std::runtime_error("the row split does not cover the label column '" + label_column + "'");
            parts = reinterpret_cast<const int8_t*>(split->bucket.data() + offset);
        }
        pass.Add(*column, parts);
    }
    return RunLabelPolicy(config, pass);
}

// A supplied Validation / Test table's label column against the Train rows'
// classes (owner Q14): its own column name, every row in `part`.
void CheckSuppliedRoleLabels(const LabelPolicy& policy, const std::shared_ptr<ArrowDataset>& arrow,
                             const std::shared_ptr<ParquetBackedDataset>& parquet, const std::string& label_column,
                             int8_t part) {
    LabelPass pass(policy.mode, label_column, policy.num_classes);
    if (arrow && arrow->GetArrowTable()) {
        const auto column = arrow->GetArrowTable()->GetColumnByName(label_column);
        if (!column) return;  // the batcher refuses a missing label column, naming it
        for (const auto& chunk : column->chunks()) pass.Add(*chunk, part);
    } else if (parquet) {
        const auto schema = parquet->GetSchema();
        if (!schema || schema->GetFieldIndex(label_column) < 0) return;
        for (int g = 0; g < parquet->GetNumRowGroups(); ++g) {
            const auto column = parquet->ReadRowGroupColumn(g, label_column);
            if (!column) throw std::runtime_error("label column '" + label_column + "' could not be read");
            for (const auto& chunk : column->chunks()) pass.Add(*chunk, part);
        }
    }
    for (const auto& warning : pass.CheckAgainst(policy)) spdlog::warn("TrainingExecutor: {}", warning);
}

} // namespace

void AttachTrainingBatcherPrefetchWrappers(
    TrainingBatcherSet& batchers,
    const TrainingConfiguration& config,
    const char* dataset_kind) {
    ApplyPrefetchWrappers(batchers, config, dataset_kind);
}

std::vector<std::string> TrainingFeatureColumnNames(const TrainingConfiguration& config,
                                                    const std::shared_ptr<arrow::Schema>& schema,
                                                    const std::string& label_column) {
    const std::string label = TrainingLabelColumn(config, label_column);
    const int label_index = schema && !label.empty() ? schema->GetFieldIndex(label) : -1;
    if (schema && config.target.origin == TargetOrigin::Input)
        return NumericBatchFeatureColumnNames(schema, {}, kSplitPartitionColumn, config.excluded_feature_columns);
    if (label_index < 0) return {};
    // The label, then a continuous target's ordered columns (the role transform's target width).
    std::vector<int> labels;
    for (const std::string& name : TrainingTargetColumns(config, schema->field(label_index)->name())) {
        const int index = schema->GetFieldIndex(name);
        if (index >= 0) labels.push_back(index);
    }
    // The builders' partition column is the run's own (kSplitPartitionColumn) or none.
    return NumericBatchFeatureColumnNames(schema, labels, kSplitPartitionColumn, config.excluded_feature_columns);
}

TrainingInputSizeResolution ResolveTabularTrainingInputSize(
    const TrainingConfiguration& config,
    const std::shared_ptr<arrow::Schema>& schema,
    const std::string& label_column) {

    if (config.is_time_series) {
        return {config.input_size, true, true};
    }
    // No label named: every numeric column is an input. A label the table
    // lacks is not counted as an input in its place: the caller refuses the
    // run (`label_column_missing`).
    const std::string label = TrainingLabelColumn(config, label_column);
    const int label_index = schema && !label.empty() ? schema->GetFieldIndex(label) : -1;
    TrainingInputSizeResolution resolution;
    resolution.input_size = label_index >= 0
        ? TrainingFeatureColumnNames(config, schema, label_column).size()
        : NumericBatchFeatureColumnNames(schema, {}, {}, config.excluded_feature_columns).size();
    resolution.has_separate_label_column = label_index >= 0;
    resolution.label_column_missing = !label.empty() && label_index < 0;
    return resolution;
}

bool AsksBalancedClassWeights(const CompiledLoss& loss) {
    if (loss.type != gui::NodeType::CrossEntropyLoss) return false;
    const auto it = loss.params.find("class_weight");
    return it != loss.params.end() && LowerAscii(TrimAscii(it->second)) == "balanced";
}

bool IsBalancedClassWeightRequest(const TrainingConfiguration& config) {
    // Any loss of the run (TOFIX251 251.15): the label policy's balanced
    // weights serve every Cross Entropy that asks for them.
    const std::vector<CompiledLoss> losses = RunLosses(config);
    return std::any_of(losses.begin(), losses.end(), AsksBalancedClassWeights);
}

size_t RunClassOutputs(const TrainingConfiguration& config) {
    if (config.metric_sampling != MetricSampling::None) return 0;
    if (config.preprocessing.has_onehot && config.preprocessing.num_classes > 0) return config.preprocessing.num_classes;
    return config.output_size;
}

LabelMode RunLabelMode(const TrainingConfiguration& config) {
    // Unresolved: the objective needs a target and the graph named no
    // column, so the label is the column the caller names (a run made in
    // code; the Engine's compile refuses such a graph).
    if (!config.target.required_by_objective ||
        (config.target.origin != TargetOrigin::DatasetColumn && config.target.origin != TargetOrigin::Unresolved))
        return LabelMode::None;
    if (config.is_time_series || config.sequence_batch.enabled || UsesValueTargets(config))
        return LabelMode::None;
    if (config.metric_sampling == MetricSampling::None && UsesScalarBinaryTargets(config.loss_type))
        return LabelMode::Binary;
    return LabelMode::ClassIndex;
}

std::shared_ptr<const LabelPolicy> TableLabelPolicy(const TrainingConfiguration& config,
                                                    const std::shared_ptr<arrow::Table>& table,
                                                    const std::string& label_column,
                                                    const std::vector<int8_t>& parts) {
    const LabelMode mode = RunLabelMode(config);
    const auto column = table && !label_column.empty() ? table->GetColumnByName(label_column) : nullptr;
    if (mode == LabelMode::None || !column || !NeedsLabelPolicy(mode, *column->type())) return nullptr;
    if (!parts.empty() && parts.size() != static_cast<size_t>(column->length()))
        throw std::runtime_error("the row parts do not cover the label column '" + label_column + "'");
    LabelPass pass(mode, label_column, RunClassOutputs(config), config.dataset_roles.policy.whole_classes);
    pass.Add(*column, parts.empty() ? nullptr : parts.data());
    return RunLabelPolicy(config, pass);
}

std::string CompileLabelRefusal(const TrainingConfiguration& config,
                                const std::shared_ptr<arrow::Table>& table,
                                const std::string& label_column) {
    const LabelMode mode = RunLabelMode(config);
    const auto column = table && !label_column.empty() ? table->GetColumnByName(label_column) : nullptr;
    if (mode == LabelMode::None || !column || !NeedsLabelPolicy(mode, *column->type())) return {};
    const size_t outputs = RunClassOutputs(config);
    struct Kept {
        std::weak_ptr<arrow::Table> table;
        std::string refusal;
    };
    using Key = std::tuple<const arrow::Table*, std::string, int, size_t>;
    static std::mutex mutex;
    static std::map<Key, Kept> kept;
    const Key key{table.get(), label_column, static_cast<int>(mode), outputs};
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = kept.find(key);
        if (found != kept.end() && found->second.table.lock() == table) return found->second.refusal;
    }
    std::string refusal;
    try {
        LabelPass pass(mode, label_column, outputs);
        pass.Add(*column);
        (void)pass.Finish();
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    std::lock_guard<std::mutex> lock(mutex);
    // Passes of tables that are gone are dropped.
    for (auto it = kept.begin(); it != kept.end();) it = it->second.table.expired() ? kept.erase(it) : std::next(it);
    kept[key] = Kept{table, refusal};
    return refusal;
}

TokenVocabularyCheck CheckTokenVocabulary(const TrainingConfiguration& config,
                                          const std::shared_ptr<arrow::Schema>& schema) {
    TokenVocabularyCheck check;
    const auto vocabulary = schema ? ReadTextTokenVocabulary(*schema) : std::nullopt;
    if (!vocabulary || config.sequence_batch.enabled) return check;
    const CompiledLayer* embedding = nullptr;
    for (const auto& layer : config.layers) {
        if (layer.type == gui::NodeType::Embedding) {
            embedding = &layer;
            break;
        }
    }
    if (!embedding) return check;
    const auto number = [embedding](const char* key, long long fallback) {
        const auto it = embedding->parameters.find(key);
        if (it == embedding->parameters.end() || it->second.empty()) return fallback;
        try {
            return std::stoll(it->second);
        } catch (...) {
            return fallback;
        }
    };
    check.embedding_node_id = embedding->node_id;
    check.embedding_name = embedding->name;
    const long long rows = number("num_embeddings", 10000);
    const long long padding = number("padding_idx", -1);
    const std::string name = "'" + embedding->name + "'";
    if (rows < static_cast<long long>(vocabulary->size)) {
        check.refusal = "Embedding " + name + " has " + std::to_string(rows) + " rows (num_embeddings), and the "
                        "Text Tokenizer's vocabulary has " + std::to_string(vocabulary->size) +
                        " tokens: an id from " + std::to_string(rows) + " up would be past its table. Set "
                        "num_embeddings to " + std::to_string(vocabulary->size) + " or more.";
    }
    if (padding >= 0 && padding != vocabulary->pad_id) {
        const std::string pad = std::to_string(vocabulary->pad_id);
        // padding_idx names a row of the table: a pad id past it cannot be
        // named until the table has that row (the Embedding refuses it).
        const std::string fix = vocabulary->pad_id < rows
                                    ? "Set padding_idx to " + pad + "."
                                    : "The pad id is past the Embedding's " + std::to_string(rows) +
                                          " rows: set num_embeddings to " + std::to_string(vocabulary->pad_id + 1) +
                                          " or more and padding_idx to " + pad + ", or padding_idx to -1.";
        check.warning = "Embedding " + name + " keeps row " + std::to_string(padding) +
                        " at zero (padding_idx), and the Text Tokenizer pads with " + pad +
                        ": the padding is learned as a token and row " + std::to_string(padding) +
                        " is a real token kept at zero. " + fix;
    }
    return check;
}

std::shared_ptr<const LabelPolicy> RunLabelPolicy(const TrainingConfiguration& config, const LabelPass& pass) {
    auto policy = pass.Finish();
    // A binary loss's number targets 0..1 are read as they are.
    if (policy->mode == LabelMode::Binary && policy->classes.empty()) {
        for (const auto& warning : policy->warnings) spdlog::warn("TrainingExecutor: {}", warning);
        return nullptr;
    }
    if (IsBalancedClassWeightRequest(config)) policy->class_weights = BalancedClassWeights(*policy);
    LogLabelPolicy(*policy);
    return policy;
}

void LeaveOutTrainRows(LabelPolicy& policy, const std::vector<int>& classes) {
    for (const int c : classes) --policy.train_counts.at(static_cast<size_t>(c));
    if (!policy.class_weights.empty()) policy.class_weights = BalancedClassWeights(policy);
}

std::shared_ptr<const LabelPolicy> ItemLabelPolicy(const TrainingConfiguration& config,
                                                   const std::vector<int>& train_classes,
                                                   const std::vector<std::string>& class_names) {
    // The classes come from the dataset's structure (folders, a CSV's class
    // column), read by a class loss.
    if (!config.target.required_by_objective || config.target.origin != TargetOrigin::DatasetStructure ||
        config.is_time_series || config.sequence_batch.enabled || UsesValueTargets(config) ||
        UsesScalarBinaryTargets(config.loss_type) || config.metric_sampling != MetricSampling::None)
        return nullptr;
    const size_t outputs = RunClassOutputs(config);
    if (outputs == 0) return nullptr;
    auto policy = std::make_shared<LabelPolicy>();
    policy->mode = LabelMode::ClassIndex;
    policy->num_classes = outputs;
    if (config.dataset_roles.policy.whole_classes) {
        // Validation and Test hold other classes: the Train classes are 0 to
        // K-1 in the set's order, the others K on.
        std::vector<bool> in_train(class_names.size(), false);
        for (const int c : train_classes)
            if (c >= 0 && static_cast<size_t>(c) < in_train.size()) in_train[static_cast<size_t>(c)] = true;
        policy->item_classes.assign(class_names.size(), 0);
        for (const bool train : {true, false}) {
            for (size_t c = 0; c < class_names.size(); ++c) {
                if (in_train[c] != train) continue;
                policy->item_classes[c] =
                    static_cast<int32_t>(policy->classes.size() + policy->other_classes.size());
                (train ? policy->classes : policy->other_classes).push_back(class_names[c]);
            }
        }
        if (policy->classes.size() != outputs)
            throw std::runtime_error("the Train part holds " + std::to_string(policy->classes.size()) +
                                     " classes, and the model has " + std::to_string(outputs) +
                                     " class outputs: compile the graph again, or set the last layer to " +
                                     std::to_string(policy->classes.size()) + " classes");
    } else {
        // The set's class names (its folders, a CSV's labels), so a class is
        // named and found by its name (ClassOf).
        policy->classes = class_names;
    }
    policy->train_counts.assign(outputs, 0);
    for (const int c : train_classes) {
        const int32_t run = policy->RunClassOf(c);
        if (run < 0) ++policy->train_missing;
        else if (static_cast<size_t>(run) < outputs) ++policy->train_counts[static_cast<size_t>(run)];
    }
    const std::vector<std::string> names = policy->AllClassNames();
    for (size_t c = 0; c < names.size(); ++c) policy->text_classes.emplace(names[c], static_cast<int32_t>(c));
    if (IsBalancedClassWeightRequest(config)) policy->class_weights = BalancedClassWeights(*policy);
    LogLabelPolicy(*policy);
    return policy;
}

std::shared_ptr<const LabelPolicy> SequenceLabelPolicy(const TrainingConfiguration& config, size_t outputs) {
    if (!config.sequence_batch.enabled) return nullptr;
    auto policy = std::make_shared<LabelPolicy>();
    policy->mode = config.sequence_batch.create_causal_lm_targets ? LabelMode::CausalLM : LabelMode::SequenceTags;
    policy->num_classes = outputs;
    policy->ignore_index = RunIgnoreIndex(config);
    return policy;
}

bool SequenceBatchesPadToLongest(const TrainingConfiguration& config, std::string* why_not) {
    const auto padded = WalkLayerInputs(config, true, [&](size_t i, bool reaching) {
        return reaching && KeepsSequenceAxis(config, i);
    });
    for (size_t i = 0; i < config.layers.size(); ++i) {
        if (padded[i] && KeepsSequenceAxis(config, i)) continue;
        if (why_not) {
            const auto& layer = config.layers[i];
            *why_not = "layer " + std::to_string(i) + (layer.name.empty() ? std::string() : " '" + layer.name + "'") +
                       (padded[i] ? " reads the padded steps" : " is not on the padded steps' path");
        }
        return false;
    }
    return true;
}

RowOrderSettings TableLoaderOrder(const TrainingConfiguration& config, int batch_size) {
    RowOrderSettings order = LoaderRowOrder(config, batch_size);
    if (UsesValueTargets(config)) order.balance_mode = "none";
    if (!config.token_padding) order.loader.batch_by = LoaderSettings::CountBy::Rows;
    return order;
}

TrainingBatcherSet BuildArrowTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ArrowDataset> dataset,
    const std::string& label_column,
    int batch_size,
    const std::shared_ptr<const LabelPolicy>* given_labels) {

    TrainingBatcherSet result;
    RequireTokenVocabulary(config, dataset && dataset->GetArrowTable() ? dataset->GetArrowTable()->schema() : nullptr);
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    if (num_workers != config.num_workers) {
        spdlog::warn("TrainingExecutor: clamping Arrow num_workers from {} to {} based on platform",
                     config.num_workers, num_workers);
    }

    spdlog::info("TrainingExecutor: Using Arrow dataset for training "
                 "(batch_size={}, shuffle={}, split_shuffle={}, train_ratio={:.2f}, time_series={}, num_workers={}, "
                 "prefetch_factor={}, seed={})",
                 batch_size, config.shuffle, config.dataset_roles.policy.shuffle, config.train_ratio,
                 config.is_time_series, num_workers, config.prefetch_factor,
                 config.dataloader_seed);

    const std::string effective_label = TrainingLabelColumn(config, label_column);

    // Every batcher reads its rows by their partition. A table the pipeline
    // run marked (TOFIX178 S0-g2) keeps its partition: the steps learned from
    // those Train rows. A time series is marked by its own split. Every other
    // table is marked here by the shared split rule; a split that cannot be
    // made stops the build with the reason (it once went on with slices in
    // file order, so a stratified, shuffled request trained unstratified and
    // unshuffled; TRN-12).
    const bool marked = dataset && dataset->GetArrowTable() &&
        dataset->GetArrowTable()->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    const std::string partition_col = kSplitPartitionColumn;
    auto effective_dataset = dataset;
    if (marked) RequireMarksKeepGroups(config, dataset->GetArrowTable());
    if (!marked && !config.is_time_series) {
        auto partitioned = AddSplitPartitionColumn(
            dataset ? dataset->GetArrowTable() : nullptr,
            SharedSplitOptions(config, label_column, "TrainingExecutor Arrow", dataset ? dataset->GetSchema() : nullptr));
        if (!partitioned.ok()) {
            throw std::runtime_error("the training, validation and test split could not be prepared: " +
                                     partitioned.status().message());
        }
        effective_dataset = std::make_shared<ArrowDataset>(
            partitioned.ValueOrDie(), dataset->GetName() + "_split");
    }
    // The partition decides each batcher's rows; the batchers' own ratio
    // slices are not used (validation share 0).
    constexpr float kNoRatioSlices = 0.0f;

    // The run's label policy from the Train rows (partition 0), the
    // Validation and Test rows checked against it, before any batcher reads
    // a label: every batcher reads its label cells through it, so no table
    // is re-encoded. Without one (a run that reads no class label) the rows
    // are read as before. A given policy (Run Test's table read whole) is
    // the trained run's: every row is checked against it as a Test row.
    if (given_labels) {
        result.label_policy = *given_labels;
        if (result.label_policy)
            CheckSuppliedRoleLabels(*result.label_policy, effective_dataset, nullptr, effective_label, 2);
    } else if (effective_dataset && !config.is_time_series) {
        const auto table = effective_dataset->GetArrowTable();
        result.label_policy = TableLabelPolicy(config, table, effective_label, PartitionValues(table));
    }

    // One role transform for every part: the target form, the columns that are
    // no input (excluded_feature_columns), Normalize. Then the rows of the
    // part's batches, as the Data Loader says.
    const RoleTransform transform = BuildRoleTransform(config, result.label_policy);
    const RowOrderSettings train_order = TableLoaderOrder(config, batch_size);
    const RowOrderSettings held_out_order = HeldOutOrder(train_order);
    const auto make_part = [&](BatcherPhase phase, int partition, const RowOrderSettings& order) {
        auto batcher = std::make_unique<ArrowDatasetBatcher>(
            effective_dataset, effective_label, batch_size, false, config.train_ratio, phase == BatcherPhase::Train,
            partition_col, partition, num_workers, phase, kNoRatioSlices, order.seed, false, "none", "max", 42,
            result.label_policy);
        batcher->SetRoleTransform(transform);
        batcher->SetLoader(order);
        return batcher;
    };
    result.arrow_train = make_part(BatcherPhase::Train, 0, train_order);
    result.arrow_val = make_part(BatcherPhase::Val, 1, held_out_order);
    result.arrow_test = make_part(BatcherPhase::Test, 2, held_out_order);

    result.num_train_samples = result.arrow_train->GetNumSamples();
    result.num_val_samples = result.arrow_val->GetNumSamples();
    result.num_test_samples = result.arrow_test->GetNumSamples();
    result.train = result.arrow_train.get();
    result.val = result.arrow_val.get();
    result.test = result.arrow_test.get();
    AttachTrainingBatcherPrefetchWrappers(result, config, "Arrow");
    spdlog::info("TrainingExecutor: Arrow split samples train={} val={} test={}",
                 result.num_train_samples, result.num_val_samples, result.num_test_samples);
    return result;
}

TrainingBatcherSet BuildParquetTrainingBatchers(
    const TrainingConfiguration& config,
    std::shared_ptr<ParquetBackedDataset> dataset,
    const std::string& label_column,
    int batch_size,
    const std::shared_ptr<const LabelPolicy>* given_labels) {

    TrainingBatcherSet result;
    RequireTokenVocabulary(config, dataset ? dataset->GetSchema() : nullptr);
    const std::string class_label =
        !config.target.primary_column.empty() ? config.target.primary_column : label_column;
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    if (num_workers != config.num_workers) {
        spdlog::warn("TrainingExecutor: clamping Parquet num_workers from {} to {} based on platform",
                     config.num_workers, num_workers);
    }

    spdlog::info("TrainingExecutor: Using Parquet-backed dataset for training "
                 "(batch_size={}, shuffle={}, split_shuffle={}, train_ratio={:.2f}, time_series={}, num_workers={}, "
                 "prefetch_factor={}, seed={})",
                 batch_size, config.shuffle, config.dataset_roles.policy.shuffle, config.train_ratio,
                 config.is_time_series, num_workers, config.prefetch_factor,
                 config.dataloader_seed);

    const std::string partition_col = config.is_time_series
        ? kSplitPartitionColumn : "";
    const std::string effective_label = TrainingLabelColumn(config, label_column);
    // The row split below decides each batcher's rows (a time series: its
    // partition column); the batchers' own ratio slices are not used.
    constexpr float kNoRatioSlices = 0.0f;

    // A row-level split (TOFIX154), one byte per row, by the in-memory path's
    // rules. A file the pipeline run marked (TOFIX178 S0-g2) keeps its
    // partition, as a marked table in memory does: the steps learned from
    // those Train rows (the marks were once ignored on disk, and the rows
    // split again by another rule). Every other file is split by the shared
    // rule with the ratios, seed and Shuffle BuildArrowTrainingBatchers
    // passes; all-Train needs no split. A time series keeps its partition
    // column. A split that cannot be made stops the build with the reason.
    const auto schema = dataset ? dataset->GetSchema() : nullptr;
    const bool marked = schema && schema->GetFieldIndex(kSplitPartitionColumn) >= 0;
    std::shared_ptr<const ParquetRowSplit> row_split;
    if (partition_col.empty() && dataset && (marked || config.train_ratio < 1.0f)) {
        // A continuous target is stratified by its quantile bins (owner Q19),
        // a time-to-event target by its event column (owner D7), as in memory.
        const SplitPartitionOptions shared = SharedSplitOptions(config, class_label, "", schema);
        const bool whole_classes = shared.whole_classes;
        const bool quantile_bins = shared.quantile_bins && shared.stratify_column.empty() && !whole_classes;
        const std::string stratify = marked              ? std::string()
                                     : whole_classes     ? class_label
                                     : shared.stratified ? (shared.stratify_column.empty() ? class_label : shared.stratify_column)
                                                         : std::string();
        std::string split_error;
        const std::array<double, 3> ratios{config.train_ratio, config.val_ratio, config.test_ratio};
        const bool grouped = !marked && !whole_classes && !shared.group_column.empty();
        if (!marked && whole_classes && !shared.group_column.empty())
            split_error = GroupsAcrossClasses(*dataset, class_label, shared.group_column);
        const auto split = !split_error.empty() ? std::shared_ptr<const ParquetRowSplit>()
            : marked  ? ParquetRowSplitFromPartition(*dataset, split_error)
            : grouped ? BuildParquetGroupSplit(*dataset, shared.group_column, ratios, shared.shuffle, shared.seed, split_error)
                      : BuildParquetRowSplit(*dataset, stratify, ratios, shared.shuffle, shared.seed, split_error,
                                             quantile_bins, whole_classes, shared.missing_is_group);
        const auto& roles = config.dataset_roles;
        if (split && marked && !shared.group_column.empty() && !roles.dev.IsSupplied() && !roles.test.IsSupplied())
            split_error = MarksPartGroups(*dataset, shared.group_column, *split);
        if (!split || !split_error.empty()) {
            throw std::runtime_error("the training, validation and test split could not be prepared: " + split_error);
        }
        spdlog::info("TrainingExecutor: Parquet row split{} train={} val={} test={} ({} in memory)",
                     marked ? " as the data steps marked the rows"
                            : grouped             ? " that keeps the rows of one '" + shared.group_column + "' together"
                            : stratify.empty()    ? ""
                            : whole_classes       ? " by whole classes of '" + stratify + "'"
                            : quantile_bins       ? " stratified by quantile bins of '" + stratify + "'"
                                                  : " stratified by '" + stratify + "'",
                     split->counts[0], split->counts[1], split->counts[2], FormatDataBytes(split->bucket.size()));
        row_split = split;
    }

    // The run's label policy from the Train bucket's rows, the Validation and
    // Test rows checked against it, a row group at a time, before any
    // batcher reads a label (as in memory). A given policy (Run Test's file
    // read whole) is the trained run's: every row is checked against it.
    if (given_labels) {
        result.label_policy = *given_labels;
        if (result.label_policy)
            CheckSuppliedRoleLabels(*result.label_policy, nullptr, dataset, effective_label, 2);
    } else if (dataset && partition_col.empty()) {
        result.label_policy = ParquetLabelPolicy(config, *dataset, effective_label, row_split.get());
    }

    const RoleTransform transform = BuildRoleTransform(config, result.label_policy);
    const RowOrderSettings train_order = TableLoaderOrder(config, batch_size);
    const RowOrderSettings held_out_order = HeldOutOrder(train_order);
    const auto make_part = [&](BatcherPhase phase, int partition, const RowOrderSettings& order) {
        auto batcher = std::make_unique<ParquetArrowBatcher>(
            dataset, effective_label, batch_size, false, config.train_ratio, phase == BatcherPhase::Train,
            partition_col, partition, num_workers, phase, kNoRatioSlices, order.seed, result.label_policy);
        if (row_split) batcher->SetRowSplit(row_split);
        batcher->SetRoleTransform(transform);
        batcher->SetLoader(order);  // after the split: it counts the split's rows (TOFIX157 A3)
        return batcher;
    };
    result.parquet_train = make_part(BatcherPhase::Train, 0, train_order);
    result.parquet_val = make_part(BatcherPhase::Val, 1, held_out_order);
    result.parquet_test = make_part(BatcherPhase::Test, 2, held_out_order);

    result.num_train_samples = result.parquet_train->GetNumSamples();
    result.num_val_samples = result.parquet_val->GetNumSamples();
    result.num_test_samples = result.parquet_test->GetNumSamples();
    result.train = result.parquet_train.get();
    result.val = result.parquet_val.get();
    result.test = result.parquet_test.get();
    AttachTrainingBatcherPrefetchWrappers(result, config, "Parquet");
    spdlog::info("TrainingExecutor: Parquet split samples train={} val={} test={}",
                 result.num_train_samples, result.num_val_samples, result.num_test_samples);
    return result;
}

ResolvedTabularBatcherBuildResult BuildResolvedTabularTrainingBatchers(
    TrainingConfiguration& config,
    const ResolvedTabularDatasets& datasets,
    int batch_size) {
    ResolvedTabularBatcherBuildResult result;
    const auto& partitions = config.dataset_roles;
    if (!partitions.train.IsSupplied()) {
        result.error_message =
            "resolved tabular partitions do not contain a Training source";
        return result;
    }

    if (datasets.train_sparse || datasets.dev_sparse || datasets.test_sparse) {
        return BuildResolvedSparseTrainingBatchers(
            config, datasets, batch_size);
    }

    if (!datasets.train_arrow && !datasets.train_parquet) {
        result.error_message = "Training Dataset '" +
            partitions.train.dataset_name +
            "' is not a registered Arrow or Parquet source";
        return result;
    }
    // A joined role is read from the Training table (its partition 1 / 2).
    const bool external_dev = partitions.dev.IsSupplied() && !partitions.dev.joined_to_training;
    const bool external_test = partitions.test.IsSupplied() && !partitions.test.joined_to_training;
    if (external_dev &&
        !datasets.dev_arrow && !datasets.dev_parquet) {
        result.error_message = "Validation Dataset '" +
            partitions.dev.dataset_name +
            "' is not a registered Arrow or Parquet source";
        return result;
    }
    if (external_test &&
        !datasets.test_arrow && !datasets.test_parquet) {
        result.error_message = "Test Dataset '" +
            partitions.test.dataset_name +
            "' is not a registered Arrow or Parquet source";
        return result;
    }

    config.train_ratio = partitions.policy.train_ratio;
    config.val_ratio = partitions.policy.dev_ratio;
    config.test_ratio = partitions.policy.test_ratio;
    config.split_seed = partitions.policy.seed;
    config.stratified = partitions.policy.stratified;
    config.has_data_split = true;

    // Construct derived roles from Train without prefetch wrappers. Supplied
    // roles are installed before wrappers are attached, keeping each wrapper
    // and its concrete owner in one final assembly step.
    auto assembly_config = config;
    assembly_config.prefetch_factor = 0;

    // ArrowDatasetBatcher and ParquetArrowBatcher express derived slices as
    // Train, then Val, then Test. If Dev is supplied but Test is not, build the
    // remaining Train-derived holdout in the Val slot and move that owner to
    // Test before installing the external Dev owner below.
    if (external_dev && !partitions.test.IsSupplied()) {
        assembly_config.val_ratio = partitions.policy.test_ratio;
        assembly_config.test_ratio = 0.0f;
    }
    // The split's Shuffle is partitions.policy.shuffle itself: the builders
    // read it there. A split or a label that cannot be read fails the build
    // with the reason. The label policy comes from the Training table's
    // Train rows; a supplied Validation / Test table is checked against it
    // (owner Q14: its classes once joined one vocabulary over every table,
    // which renumbered Train's).
    std::shared_ptr<const LabelPolicy> label_policy;
    try {
        result.batchers = datasets.train_arrow
            ? BuildArrowTrainingBatchers(
                  assembly_config,
                  datasets.train_arrow,
                  partitions.train.label_column,
                  batch_size)
            : BuildParquetTrainingBatchers(
                  assembly_config,
                  datasets.train_parquet,
                  partitions.train.label_column,
                  batch_size);
        label_policy = result.batchers.label_policy;
        if (label_policy && external_dev)
            CheckSuppliedRoleLabels(*label_policy, datasets.dev_arrow, datasets.dev_parquet,
                                    partitions.dev.label_column, 1);
        if (label_policy && external_test)
            CheckSuppliedRoleLabels(*label_policy, datasets.test_arrow, datasets.test_parquet,
                                    partitions.test.label_column, 2);
    } catch (const std::exception& error) {
        result.error_message = error.what();
        return result;
    }

    if (external_dev && !partitions.test.IsSupplied()) {
        result.batchers.arrow_test = std::move(result.batchers.arrow_val);
        result.batchers.parquet_test = std::move(result.batchers.parquet_val);
        result.batchers.val = nullptr;
        result.batchers.test = result.batchers.arrow_test
            ? static_cast<IBatcher*>(result.batchers.arrow_test.get())
            : static_cast<IBatcher*>(result.batchers.parquet_test.get());
    }

    // A supplied table not joined to the Training table gets Train's role
    // transform, read by its own label column (a continuous target's
    // <label>_1 ... columns by that name), and Train's fitted target
    // transform on its targets (owner Q20: the Training branch's steps did
    // not run on its rows). A joined role is a part of the split: it has
    // Train's transform already.
    const int num_workers = ClampNumWorkersToPlatform(config.num_workers);
    const RoleTransform train_transform = BuildRoleTransform(config, label_policy);
    const RowOrderSettings held_out_order = HeldOutOrder(TableLoaderOrder(config, batch_size));
    const auto label_of = [&config](const DatasetSourceRef& role) {
        return config.target.origin == TargetOrigin::Input ? std::string() : role.label_column;
    };
    try {
        const auto make_arrow_role = [&](const std::shared_ptr<ArrowDataset>& dataset,
                                         const DatasetSourceRef& role, const char* role_name) {
            auto batcher = std::make_unique<ArrowDatasetBatcher>(
                dataset, label_of(role), batch_size, false, 1.0f, true, "", 0,
                num_workers, BatcherPhase::Train, 0.0f,
                held_out_order.seed, false, "none", "max", 42, label_policy);
            batcher->SetRoleTransform(SuppliedRoleTransform(config, train_transform, role, role_name));
            batcher->SetLoader(held_out_order);
            return batcher;
        };
        const auto make_parquet_role = [&, batch_size](const std::shared_ptr<ParquetBackedDataset>& dataset,
                                                       const DatasetSourceRef& role, const char* role_name) {
            auto batcher = std::make_unique<ParquetArrowBatcher>(
                dataset, label_of(role), batch_size, false, 1.0f, true, "", 0,
                num_workers, BatcherPhase::Train, 0.0f, held_out_order.seed, label_policy);
            batcher->SetRoleTransform(SuppliedRoleTransform(config, train_transform, role, role_name));
            batcher->SetLoader(held_out_order);
            return batcher;
        };

        if (external_dev && datasets.dev_arrow) {
            result.batchers.parquet_val.reset();
            result.batchers.arrow_val = make_arrow_role(datasets.dev_arrow, partitions.dev, "Validation");
            result.batchers.val = result.batchers.arrow_val.get();
        } else if (external_dev && datasets.dev_parquet) {
            result.batchers.arrow_val.reset();
            result.batchers.parquet_val = make_parquet_role(datasets.dev_parquet, partitions.dev, "Validation");
            result.batchers.val = result.batchers.parquet_val.get();
        }
        if (external_test && datasets.test_arrow) {
            result.batchers.parquet_test.reset();
            result.batchers.arrow_test = make_arrow_role(datasets.test_arrow, partitions.test, "Test");
            result.batchers.test = result.batchers.arrow_test.get();
        } else if (external_test && datasets.test_parquet) {
            result.batchers.arrow_test.reset();
            result.batchers.parquet_test = make_parquet_role(datasets.test_parquet, partitions.test, "Test");
            result.batchers.test = result.batchers.parquet_test.get();
        }
    } catch (const std::exception& error) {
        result.error_message = error.what();
        return result;
    }

    result.batchers.num_train_samples = result.batchers.train
        ? result.batchers.train->GetNumSamples() : 0;
    result.batchers.num_val_samples = result.batchers.val
        ? result.batchers.val->GetNumSamples() : 0;
    result.batchers.num_test_samples = result.batchers.test
        ? result.batchers.test->GetNumSamples() : 0;
    FinalizePartitionManifest(
        config.dataset_roles,
        static_cast<int64_t>(result.batchers.num_train_samples),
        static_cast<int64_t>(result.batchers.num_val_samples),
        static_cast<int64_t>(result.batchers.num_test_samples));
    AttachTrainingBatcherPrefetchWrappers(
        result.batchers, config, "resolved tabular partitions");

    spdlog::info(
        "Resolved tabular partitions: train={} dev={} test={} samples; "
        "external dev={}, external test={}",
        result.batchers.num_train_samples,
        result.batchers.num_val_samples,
        result.batchers.num_test_samples,
        partitions.dev.IsSupplied(),
        partitions.test.IsSupplied());
    return result;
}

TrainPartBatcher BuildTrainPartBatcher(const TrainingConfiguration& config, std::shared_ptr<ArrowDataset> dataset,
                                       const std::string& label_column, int batch_size) {
    // The table builder over the run's split (the Train part alone is
    // kept): its label policy from the Train rows, its role transform.
    auto run = config;
    run.prefetch_factor = 0;
    auto set = BuildArrowTrainingBatchers(run, std::move(dataset), label_column, batch_size);
    TrainPartBatcher part;
    part.label_policy = set.label_policy;
    part.input_size = set.arrow_train->FeatureCount();
    part.batcher = std::move(set.arrow_train);
    return part;
}

RoleBatchers TakeRoleBatchers(TrainingBatcherSet batchers) {
    auto take = [](std::unique_ptr<IBatcher> prefetch,
                   std::unique_ptr<ArrowDatasetBatcher> arrow,
                   std::unique_ptr<ParquetArrowBatcher> parquet,
                   std::unique_ptr<SparseFeatureDatasetBatcher> sparse) {
        std::shared_ptr<IBatcher> source;
        if (arrow) {
            source = std::shared_ptr<IBatcher>(std::move(arrow));
        } else if (parquet) {
            source = std::shared_ptr<IBatcher>(std::move(parquet));
        } else if (sparse) {
            source = std::shared_ptr<IBatcher>(std::move(sparse));
        }

        if (!prefetch) {
            return source;
        }

        // ApplyPrefetchWrappers initially uses a non-owning reference so the
        // concrete batchers remain inspectable in TrainingBatcherSet. When the
        // set crosses into resolved-role ownership, transfer that concrete
        // source into the wrapper before the local owners are destroyed.
        // Otherwise the wrapper retains a dangling pointer and crashes on its
        // first GetNumSamples/GetNextBatch call.
        auto* wrapper = static_cast<PrefetchBatcher*>(prefetch.get());
        wrapper->AdoptSourceOwnership(std::move(source));
        return std::shared_ptr<IBatcher>(std::move(prefetch));
    };

    RoleBatchers resolved;
    resolved.labels = std::move(batchers.label_policy);
    resolved.train = take(std::move(batchers.prefetch_train),
                          std::move(batchers.arrow_train),
                          std::move(batchers.parquet_train),
                          std::move(batchers.sparse_train));
    resolved.dev = take(std::move(batchers.prefetch_val),
                        std::move(batchers.arrow_val),
                        std::move(batchers.parquet_val),
                        std::move(batchers.sparse_val));
    resolved.test = take(std::move(batchers.prefetch_test),
                         std::move(batchers.arrow_test),
                         std::move(batchers.parquet_test),
                         std::move(batchers.sparse_test));
    return resolved;
}
} // namespace cyxwiz
