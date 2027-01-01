#include "debug_sample_source.h"
#include "arrow_dataset.h"
#include "debug_preparation.h"
#include "debug_host_read.h"
#include "sample_trace_sources.h"
#include "normalize_from_training.h"
#include "studio_live_debug.h"
#include "training_trace_collector.h"
#include <spdlog/spdlog.h>

#include "parquet_backed_dataset.h"
#include "text_token_metadata.h"
#include "audio_dataset_batcher.h"
#include "data_registry.h"
#include "debug_executor.h"
#include "loss_node_types.h"
#include "speech_batcher.h"
#include "graph_training_prep.h"
#include "image_batchers.h"
#include "sparse_feature_dataset.h"
#include "training_batcher_setup.h"

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

TrainingBatcherSet BuildDebugTableBatchers(TrainingConfiguration& config, int batch_size) {
    auto& data = DataRegistry::Instance();
    const auto& name = config.dataset_name;
    auto& roles = config.dataset_roles;
    if (roles.dev.IsSupplied() || roles.test.IsSupplied() || data.IsSparseFeatureDataset(name)) {
        LaunchBlock block;
        if (!ValidateSuppliedRolePreflight(roles, config, block))
            throw std::runtime_error(block.error_message.empty() ? block.detail : block.error_message);
        ResolvedTabularDatasets sets;
        const auto fill = [&](const auto& role, auto& table, auto& disk, auto& sparse) {
            if (role.dataset_name.empty() || role.joined_to_training) return;
            table = data.GetArrowDataset(role.dataset_name);
            if (!table) disk = data.GetParquetBackedDataset(role.dataset_name);
            if (!table && !disk) sparse = data.GetSparseFeatureDataset(role.dataset_name);
        };
        fill(roles.train, sets.train_arrow, sets.train_parquet, sets.train_sparse);
        fill(roles.dev, sets.dev_arrow, sets.dev_parquet, sets.dev_sparse);
        fill(roles.test, sets.test_arrow, sets.test_parquet, sets.test_sparse);
        auto built = BuildResolvedTabularTrainingBatchers(config, sets, batch_size);
        if (!built.ok()) throw std::runtime_error(built.error_message);
        return std::move(built.batchers);
    }
    if (auto table = data.GetArrowDataset(name))
        return BuildArrowTrainingBatchers(config, table, roles.train.label_column, batch_size);
    if (auto disk = data.GetParquetBackedDataset(name))
        return BuildParquetTrainingBatchers(config, disk, roles.train.label_column, batch_size);
    throw std::runtime_error("Load the training dataset " + name + " before preparing a sample.");
}

// Once per recording, before prefetch or balancing can advance the reader.
// Never use a gallery, a split ratio or a supplied validation file for this fill.
void debug_prep::CaptureReference(History& history, const TrainingConfiguration& config, IBatcher* train,
                                  IBatcher* validation, const std::function<bool()>& stop) {
    history.reference = {};
    if (!train || config.HasFields() || config.layers.empty() || config.is_time_series ||
        config.layers.front().type == gui::NodeType::Embedding || (stop && stop())) return;
    const auto* owner = sample_trace::Prepared(train);
    if (!dynamic_cast<const ArrowDatasetBatcher*>(owner) && !dynamic_cast<const ParquetArrowBatcher*>(owner)) return;
    try {
        const size_t width = train->FeatureColumnNames().size();
        if (!width || width > TrainingReference::kWidth) return;
        const auto members = train->TrainSourceItems();
        if (!members || members->empty() || (stop && stop())) return;
        TrainingReference ref;
        ref.available = members->size();
        ref.used = std::min({ref.available, TrainingReference::kRows, (size_t{1} << 20) / width});
        std::vector<size_t> selected;
        selected.reserve(ref.used);
        for (size_t i = 0; i < ref.used; ++i)
            selected.push_back((*members)[i * ref.available / ref.used]);
        // A supplied validation file can have the same row numbers as Train.
        // Only a reader of the very same table can apply its evaluation transform.
        auto* reader = sample_trace::Shares(owner, sample_trace::Prepared(validation)) ? validation : train;
        const auto rows = reader->GetSourceSamples(selected);
        if (!rows || rows->size != ref.used || rows->HasFields() || (stop && stop()) ||
            rows->data.Shape() != std::vector<size_t>{ref.used, width}) return;
        const auto by_row = af::moddims(rows->data.GetRowMajorFlatArray().as(f32),
                                         static_cast<dim_t>(width), static_cast<dim_t>(ref.used));
        ref.means.resize(width);
        ReadDebugValues(af::mean(by_row, 1), ref.means.data(), "CaptureReference", "training feature means");
        if (ref.Valid()) history.reference = std::move(ref);
    } catch (const std::exception& e) {
        spdlog::debug("Training reference unavailable: {}", e.what());
    }
}

namespace {

// Streaming and partial debug runs may have no shared in-memory row
// history. Read the prepared artifact's schema only, without loading a batch.
void CaptureVocabulary(debug_prep::History& history, DataRegistry& registry, const std::string& dataset) {
    if (const auto table = registry.GetArrowDataset(dataset)) {
        if (const auto schema = table->GetSchema())
            history.vocabulary = sample_trace::ReadVocabularyAudit(*schema, table->GetNumRows());
    } else if (const auto disk = registry.GetParquetBackedDataset(dataset)) {
        if (const auto schema = disk->GetSchema())
            history.vocabulary = sample_trace::ReadVocabularyAudit(*schema, disk->GetNumRows());
    }
}

const char* PartName(const std::optional<BatcherPhase>& part) {
    if (!part) return "left out of the split";
    switch (*part) {
        case BatcherPhase::Train: return "train";
        case BatcherPhase::Val: return "validation";
        case BatcherPhase::Test: return "test";
    }
    return "left out of the split";
}

// Local Debug keeps the selected row first. Read peers from the split
// owner, then fetch all of them through the same validation transform.
std::vector<size_t> ComparisonRows(const IBatcher& owner, BatcherPhase part, const DebugSampleRequest& request) {
    constexpr size_t limit = kDebugComparisonRows;
    std::vector<size_t> rows{request.index};
    if (const auto* memory = dynamic_cast<const ArrowDatasetBatcher*>(&owner)) {
        // SourceSamplePart is a linear scan on Arrow. Visit its canonical
        // membership once, without reading any feature or target columns.
        std::string error;
        if (!memory->VisitPartColumns({}, [&](const auto&, const auto& members, auto&) {
                for (int64_t member : members) {
                    if (static_cast<size_t>(member) != request.index) rows.push_back(static_cast<size_t>(member));
                    if (rows.size() == limit) break;
                }
                return true;
            }, error)) throw std::runtime_error(error);
    } else {
        // Disk-backed membership is indexed by source row. Bound the search
        // even for a very sparse split, and never assume adjacent rows belong.
        const size_t total = owner.SourceSampleCount();
        size_t row = request.index;
        for (size_t i = 1; i < total && i <= 4096 && rows.size() < limit; ++i) {
            if (request.stop && request.stop()) break;
            if (++row == total) row = 0;
            if (owner.SourceSamplePart(row) == part) rows.push_back(row);
        }
    }
    return rows;
}

DebugSample Take(IBatcher& source, std::initializer_list<const IBatcher*> parts, const DebugSampleRequest& request,
                 const std::string& item, const std::string& dataset,
                 std::optional<DebugTableSplit> split = std::nullopt, bool compare_rows = false) {
    DebugSample sample;
    const size_t index = request.index;
    size_t count = request.count;
    size_t stride = 1;
    if (request.spread) {
        if (const size_t total = source.SourceSampleCount(); total > index) {
            const auto spread = SpreadItems(total, index, count);
            count = spread.count;
            stride = spread.stride;
        }
    }
    size_t taken = 0;
    std::optional<BatcherPhase> part;
    const IBatcher* owner = nullptr;
    for (const IBatcher* candidate : parts) {
        if (!candidate) continue;
        part = candidate->SourceSamplePart(index);
        if (part) {
            owner = candidate;
            break;
        }
    }
    std::optional<Batch> batch;
    if (compare_rows) {
        if (!owner) {
            sample.unavailable = "cannot verify the selected row's split for comparison";
            return sample;
        }
        sample.item_indices = ComparisonRows(*owner, *part, request);
        taken = sample.item_indices.size();
        batch = source.GetSourceSamples(sample.item_indices);
        if (batch && batch->size != taken) {
            sample.unavailable = "the batcher did not return every requested comparison row";
            return sample;
        }
    } else {
        batch = GetSourceSampleRange(source, index, count, &taken, stride);
        for (size_t i = 0; i < taken; ++i) sample.item_indices.push_back(index + i * stride);
    }
    if (!batch) {
        sample.unavailable = "this data's batcher cannot reach an item by number yet";
        return sample;
    }
    // No values (a default data tensor counts one element, so its count
    // alone took it for a sample).
    if (!batch->HasFields() && !TensorHasValues(batch->data)) {
        sample.unavailable = "this data's batches carry sparse (CSR) features, which Local Debug does not feed yet";
        return sample;
    }
    if (split) {
        split->selected_part = PartName(part);
        sample.table_split = std::move(split);
    }
    if (batch->HasFields()) {
        sample.named_sample = std::make_shared<const Batch>(std::move(*batch));
    } else {
        sample.features = std::move(batch->data);
        sample.labels = std::move(batch->labels);
    }
    for (size_t row : sample.item_indices) {
        auto name = source.SourceSampleName(row);
        if (compare_rows && name.empty()) name = "Row " + std::to_string(row);
        sample.item_names.push_back(std::move(name));
    }
    sample.class_names = source.ClassNames();
    if (compare_rows) {
        sample.description = "row " + std::to_string(index) + " · " + PartName(part) + " · " +
                             std::to_string(taken) + (taken == 1 ? " row" : " rows") + " for comparison";
        return sample;
    }
    sample.description = taken == 1 ? item + " " + std::to_string(index) + " of " + dataset + ", " + PartName(part)
                         : stride > 1 ? std::to_string(taken) + " " + item + "s of " + dataset + ", every " +
                                            std::to_string(stride) + "th from " + item + " " + std::to_string(index)
                                      : item + "s " + std::to_string(index) + "-" + std::to_string(index + taken - 1) +
                                            " of " + dataset + ", the first in " + PartName(part);
    return sample;
}

// A table, as Train reads it: the data steps before the Data Split (run, or
// from the prepared-data cache), the runtime label and width, then the
// batchers training builds (split, label encoding, Normalize, label form).
DebugSample TableSample(TrainingConfiguration& config, const DebugSampleRequest& request) {
    DebugSample sample;
    auto& registry = DataRegistry::Instance();
    const auto source_name = config.dataset_name;
    const auto source_table = request.preparation ? registry.GetArrowDataset(source_name) : nullptr;
    int prepared_node = -1;
    sample.unavailable = PrepareDebugTable(config, request, &prepared_node);
    if (!sample.ok()) return sample;
    const auto& dataset = config.dataset_name;
    const auto& label = config.dataset_roles.train.label_column;
    // Keep the cache key for model construction. Identify the text source
    // and actual input width in the user-facing sample description.
    const bool prepared_text = config.preprocessing_domain == PreprocessingDomain::Text && source_name != dataset;
    // In memory, on disk (Parquet) or sparse features, as Train picks them.
    const auto table = registry.GetArrowDataset(dataset);
    const auto disk = table ? nullptr : registry.GetParquetBackedDataset(dataset);
    const auto sparse = table || disk ? nullptr : registry.GetSparseFeatureDataset(dataset);
    if (!table && !disk && !sparse) {
        sample.unavailable = "'" + dataset + "' is not a loaded table";
        return sample;
    }
    TrainingBatcherSet set;
    if (table) {
        set = BuildArrowTrainingBatchers(config, table, label, 1);
        if (set.arrow_train && config.preprocessing_domain == PreprocessingDomain::Text) {
            config.input_size = set.arrow_train->FeatureCount();
            config.input_shape = {config.input_size};
        }
    } else if (disk) {
        set = BuildParquetTrainingBatchers(config, disk, label, 1);
    } else {
        // Sparse features train through the resolved partitions (TabularLoader).
        ResolvedTabularDatasets datasets;
        datasets.train_sparse = sparse;
        auto built = BuildResolvedTabularTrainingBatchers(config, datasets, 1);
        if (!built.ok()) {
            sample.unavailable = "the sparse batchers could not be built: " + built.error_message;
            return sample;
        }
        set = std::move(built.batchers);
    }
    // The spread request belongs to the independent layer gallery.
    const bool compare_rows = !request.spread && LossComparesRows(config.loss_type);
    if (set.arrow_val) {
        auto& pre = config.preprocessing;
        if (set.arrow_train && pre.has_normalization && pre.norm_statistics == "training") {
            std::string why;
            if (!pre.norm_measured && !MeasureNormalizationOnTrain(*set.arrow_train, pre, why)) {
                sample.unavailable = "Could not measure Normalize on Train. " + why;
                return sample;
            }
            ApplyNormalization(pre, *set.arrow_val);
        }
        std::optional<DebugTableSplit> split;
        if (config.has_data_split && set.arrow_train && set.arrow_test) {
            split = DebugTableSplit{config.data_split_node_id, config.data_source_node_id, request.index,
                                    set.arrow_train->PartitionRowCount(), set.arrow_val->PartitionRowCount(),
                                    set.arrow_test->PartitionRowCount(), {}};
        }
        const auto description = prepared_text
            ? (source_name.empty() ? std::string("prepared text") : source_name) + " (" +
                  std::to_string(set.arrow_val->FeatureCount()) + " prepared features)"
            : dataset;
        sample = Take(*set.arrow_val, {set.arrow_train.get(), set.arrow_val.get(), set.arrow_test.get()}, request,
                      "row", description, std::move(split), compare_rows);
        if (request.preparation && sample.ok() && table && set.arrow_train && set.arrow_test) {
            try {
                debug_prep::CaptureTable(*request.preparation, request, config,
                    source_table ? source_table->GetArrowTable() : nullptr, table->GetArrowTable(),
                    *set.arrow_train, *set.arrow_val, *set.arrow_test);
            } catch (const std::exception&) {
                request.preparation->reason = "The row could not be inspected.";
            }
        }
        if (sample.ok() && table && prepared_node >= 0) {
            const auto output = table->GetArrowTable();
            if (output) {
                sample.prepared_table = DebugPreparedTable{
                    prepared_node, config.data_source_node_id, request.index,
                    static_cast<size_t>(output->num_rows()), static_cast<size_t>(output->num_columns())};
            }
        }
    } else if (set.parquet_val)
        sample = Take(*set.parquet_val, {set.parquet_train.get(), set.parquet_val.get(), set.parquet_test.get()},
                      request, "row", dataset, std::nullopt, compare_rows);
    else if (set.sparse_val)
        sample = Take(*set.sparse_val, {set.sparse_train.get(), set.sparse_val.get(), set.sparse_test.get()},
                      request, "row", dataset);
    else
        sample.unavailable = "the table's batchers could not be built";
    if (sample.ok() && request.preparation && request.capture_reference && !request.spread) {
        auto& history = *request.preparation;
        const auto& roles = config.dataset_roles;
        if (roles.dev.IsSupplied() || roles.test.IsSupplied()) {
            // Local inspection reads the chosen source row. Resolve separate roles
            // independently, just as Smoke/Train do, for the reference membership.
            try {
                auto reference_config = config;
                reference_config.prefetch_factor = 0;
                auto resolved = BuildDebugTableBatchers(reference_config, 1);
                const auto& pre = config.preprocessing;
                if (resolved.train && pre.has_normalization && pre.norm_measured)
                    ApplyNormalization(pre, *resolved.train);
                debug_prep::CaptureReference(history, reference_config, resolved.train, nullptr, request.stop);
            } catch (const std::exception& e) {
                spdlog::debug("Supplied training reference unavailable: {}", e.what());
            }
        } else {
            debug_prep::CaptureReference(history, config, set.train, set.val, request.stop);
        }
    }
    sample.label_policy = set.label_policy;
    return sample;
}

}  // namespace

std::string PrepareDebugTable(TrainingConfiguration& config, const DebugSampleRequest& request, int* prepared_node) {
    if (prepared_node) *prepared_node = -1;
    auto& registry = DataRegistry::Instance();
    const bool text = config.preprocessing_domain == PreprocessingDomain::Text;
    auto dataset = config.dataset_name;
    if (request.preparation) {
        // Full Workflow can inspect multiple batches and then the selected
        // Local Debug row. Keep earlier observations, never reuse its row values.
        auto stages = std::move(request.preparation->stages);
        *request.preparation = {};
        request.preparation->stages = std::move(stages);
        request.preparation->source = config.data_source_node_id;
        request.preparation->origin = "Direct input";
    }
    // Text steps can produce token columns even when the general pipeline
    // flag is false. Always follow the graph feeder in that case, as Train does.
    if ((config.training_data_needs_pipeline_run || text || config.is_time_series || config.sequence_batch.enabled) && request.nodes && request.links) {
        const int feeder = TrainingInputFeeder(*request.nodes, *request.links);
        if (feeder >= 0) {
            const auto prepared = PrepareStepResult(*request.nodes, *request.links, feeder, registry, request.roots,
                                                    request.cache_config, request.stop, {}, nullptr, nullptr,
                                                    request.preparation != nullptr);
            if (request.preparation) debug_prep::ObserveSteps(*request.preparation, prepared, request);
            if (prepared.cancelled) return "stopped while the data steps ran";
            if (!prepared.ok) return "the data steps before the Data Split failed: " + prepared.error;
            dataset = prepared.dataset;
            if (prepared_node && (prepared.ran || prepared.from_disk)) *prepared_node = feeder;
        }
        if (text && !config.sequence_batch.enabled && dataset == config.dataset_name && !registry.IsSparseFeatureDataset(dataset))
            return "Text reaches the model untokenized. Add a tokenizer or vectorizer.";
    }
    auto& train = config.dataset_roles.train;
    auto label = train.label_column;
    if (label.empty() && request.nodes)
        label = FindGraphLabelColumn(*request.nodes, config.dataset_name, config.data_source_node_id);
    const auto resolved = ResolveRuntimeLabelColumn(dataset, label, config, request.nodes);
    if (!resolved.error.empty()) return resolved.error;
    ReconcileRuntimeDatasetTarget(config, resolved.column, dataset);
    ReconcileRuntimeTabularFeatureWidth(dataset, resolved.column, config);
    config.dataset_name = dataset;
    train.dataset_name = dataset;
    train.label_column = resolved.column;
    if (request.preparation) CaptureVocabulary(*request.preparation, registry, dataset);
    return {};
}

DebugSample MakeDebugSample(TrainingConfiguration& config, const DebugSampleRequest& request) {
    DebugSample sample;
    try {
        auto& registry = DataRegistry::Instance();
        const auto named = config.HasFields() ? registry.CopyAudioDatasetEntry(config.dataset_name) : std::nullopt;
        if (config.HasFields() && (!named || RunLosses(config).at(0).target_part.empty())) {
            sample.unavailable = kMissingDebugFields;
            return sample;
        }
        if (const auto& entry = named; entry && entry->paired) {
            auto source = MakeSpeechTrainingBatcher(*entry, config, 1, AudioTrainingSplit(config));
            ApplyAudioInputShape(source->FeatureShape(), config);
            source->PrepareData(request.stop);
            config.fitted_steps = source->PrepareFittedSteps(config.fitted_steps, config.fitted_steps.empty(), request.stop);
            return Take(*source, {source.get()}, request, "recording", config.dataset_name);
        }
        if (const auto found = registry.CopyImageDatasetEntry(config.dataset_name)) {
            const auto& entry = *found;
            // The batcher training and Run Test make (MakeImageBatcher), one image per batch.
            // Its label policy from the Train part, as the run makes it.
            std::shared_ptr<const LabelPolicy> labels;
            auto batcher = MakeImageBatcher(entry, config, 1, ImageSplitOf(config), request.stop, &labels);
            DebugSample taken = Take(*batcher, {batcher.get()}, request, "image",
                                     config.dataset_name);
            taken.class_names = entry.ShownClassNames();  // with the names typed on the Data Input
            taken.label_policy = labels;
            return taken;
        }
        if (const auto entry = registry.CopyAudioDatasetEntry(config.dataset_name)) {
            if (std::string refusal = AudioPairedSpeechRefusal(config.dataset_name, *entry); !refusal.empty()) {
                sample.unavailable = std::move(refusal);
                return sample;
            }
            // The batcher training makes, one clip per batch; the model's
            // input follows its features (or the raw waveform), as it does for Train.
            std::shared_ptr<const LabelPolicy> labels;
            auto batcher = MakeAudioTrainingBatcher(*entry, config, 1, AudioTrainingSplit(config), &labels);
            if (batcher->GetNumSamples() == 0) {
                sample.unavailable = "the audio dataset has no clips";
                return sample;
            }
            ApplyAudioInputShape(batcher->FeatureShape(), config);
            // The noises and rooms a Validation clip gets, when it gets any.
            if (config.audio_preprocessing.AugmentsHeldOut()) (void)ReadAugmentationRecordings(*batcher, config);
            // The prepared audio set training reads (made once, or opened).
            batcher->PrepareData(request.stop);
            // Per-bin statistics as a run fits them on the Train clips.
            batcher->PrepareFittedSteps(config.fitted_steps, config.fitted_steps.empty());
            DebugSample taken = Take(*batcher, {batcher.get()}, request, "clip", config.dataset_name);
            taken.label_policy = labels;
            return taken;
        }
        if (config.sequence_batch.enabled) {
            sample.unavailable = "picking a sequence (token tagging) sample comes later";
            return sample;
        }
        if (registry.GetArrowDataset(config.dataset_name) || registry.GetParquetBackedDataset(config.dataset_name) ||
            registry.GetSparseFeatureDataset(config.dataset_name) || config.training_data_needs_pipeline_run ||
            config.preprocessing_domain == PreprocessingDomain::Text)
            return TableSample(config, request);
        sample.unavailable = config.dataset_name.empty()
                                 ? "the graph's data is not loaded"
                                 : "picking a sample of '" + config.dataset_name + "' (this data kind) comes later";
    } catch (const std::exception& e) {
        sample.unavailable = e.what();
    }
    return sample;
}

void debug_prep::BindTraining(StudioLiveDebug& live, const DebugSampleRequest& graph,
                              const std::string& input, uint64_t revision) {
    if (!graph.nodes || !graph.links) return;
    live.on_prepared = [nodes = *graph.nodes, links = *graph.links, row = graph.index, input, revision,
                        capture_reference = graph.capture_reference](
        const std::string& run, const TrainingConfiguration& config,
        IBatcher* train, IBatcher* validation, IBatcher* test) {
        auto h = std::make_shared<History>();
        h->origin = "Training input";
        const auto trace = TrainingTraceCollector::Instance().Snapshot();
        if (trace.run_id == run) {
            for (const auto& event : trace.materialization_events) {
                if (event.metric_scope == "materialization") h->origin = event.stage;
                h->stages.push_back({event.node_id, event.stage, event.status});
                if (h->stages.size() > kEvents) h->stages.erase(h->stages.begin());
            }
        }
        if (train && validation && test) {
            auto& registry = DataRegistry::Instance();
            const auto source = registry.GetArrowDataset(input);
            const auto result = registry.GetArrowDataset(config.dataset_name);
            DebugSampleRequest request;
            request.index = row;
            request.nodes = &nodes;
            request.links = &links;
            CaptureTable(*h, request, config,
                         source ? source->GetArrowTable() : nullptr, result ? result->GetArrowTable() : nullptr,
                         *train, *validation, *test);
        } else h->reason = "This training source has no shared row history.";
        if (capture_reference) CaptureReference(*h, config, train, validation);
        if (!h->vocabulary.Available()) CaptureVocabulary(*h, DataRegistry::Instance(), config.dataset_name);
        if (!Save(*h, run, revision, true)) spdlog::warn("Studio Debugger: could not save preparation for {}", run);
        return h;
    };
}

}  // namespace cyxwiz
