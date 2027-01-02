#include "training_recipe.h"

#include "arrow_dataset.h"
#include "audio_preparation.h"
#include "graph_compiler_dataset_hooks.h"
#include "input_as_answer.h"
#include "label_column_resolver.h"
#include "label_policy.h"
#include "model_builder.h"
#include "parquet_backed_dataset.h"
#include "path_text.h"
#include "pins_batcher.h"
#include "prefetch_batcher.h"
#include "role_transform.h"
#include "run_pins.h"
#include "sequence_arrow_batcher.h"
#include "table_feature_order.h"
#include "training_batcher_setup.h"
#include "worker_defaults.h"

#include <spdlog/spdlog.h>

#include <cstdio>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

void NormalizeTrainingNumWorkers(TrainingConfiguration& config) {
    const int requested = config.num_workers;
    const int normalized = ClampNumWorkersToPlatform(requested);
    if (normalized != requested) {
        spdlog::warn("TrainingRecipe: clamping num_workers from {} to {} based on platform", requested, normalized);
        config.num_workers = normalized;
    } else if (config.num_workers > 0) {
        spdlog::info("TrainingRecipe: using num_workers={}", config.num_workers);
    }
}

// The model's input width from the table: every numeric column but the label
// (and the compiler's own width for time-series windows); with no label
// named, every numeric column. False with `error` when the run names a label
// the table does not have: the run is not made (it once went on with every
// column, the missing label's stand-in among them, counted as an input).
bool ResolveTableInputSize(TrainingConfiguration& config, const std::shared_ptr<arrow::Schema>& schema,
                           const std::string& label_column, size_t rows, size_t columns, const char* kind,
                           std::string& error) {
    const auto input_resolution = ResolveTabularTrainingInputSize(config, schema, label_column);
    if (input_resolution.label_column_missing) {
        error = "the label column '" + label_column + "' is not in the " + kind + " dataset" +
                (schema ? " (columns: " + ColumnNamesOf(*schema) + ")" : std::string()) +
                "; pick the Label column on the Data Input or the Data Split";
        return false;
    }
    config.input_size = input_resolution.input_size;
    // The steps before the Data Split may have made more or fewer columns than
    // Compile knew.
    for (const CompiledLoss& loss : config.losses) {
        if (config.HasFields() || !LearnsItsInput(config, loss) || loss.output_size == config.input_size) continue;
        error = "the loss '" + loss.label + "' compares the model with the " + std::to_string(config.input_size) +
                " numbers of a row, and the model gives " + std::to_string(loss.output_size) + ": set the last layer's units to " +
                std::to_string(config.input_size);
        return false;
    }
    if (input_resolution.used_compiled_override) {
        spdlog::info("TrainingRecipe: {} dataset has {} rows, {} cols, input_size={} (from GraphCompiler's "
                     "TimeSeriesWindow override)", kind, rows, columns, config.input_size);
    } else if (input_resolution.has_separate_label_column) {
        spdlog::info("TrainingRecipe: {} dataset has {} rows, {} cols, input_size={} (label '{}')", kind, rows,
                     columns, config.input_size, label_column);
    } else {
        spdlog::info("TrainingRecipe: {} dataset has {} rows, {} cols, input_size={} (no label column)", kind, rows,
                     columns, config.input_size);
    }
    return true;
}

// Every row of a table through the train phase (whole-dataset semantics),
// without the run's other roles: a table given as Test is not split again.
TrainingConfiguration WholeTableConfig(const TrainingConfiguration& config) {
    TrainingConfiguration whole = ConfigureTestDatasetScope(config, TestDatasetScope::EntireProvidedDataset);
    whole.dataset_roles.dev = {};
    whole.dataset_roles.test = {};
    return whole;
}

// The test part of a table's batchers (the train part when the table is the
// test set whole); the set lives as long as the role's batcher.
TestRoleBatcher RoleFromBatcherSet(TrainingBatcherSet set, bool whole) {
    auto owned = std::make_shared<TrainingBatcherSet>(std::move(set));
    TestRoleBatcher role;
    if (IBatcher* chosen = whole ? owned->train : owned->test) {
        role.rows = std::shared_ptr<IBatcher>(owned, chosen);
        role.class_names = chosen->ClassNames();
    }
    role.labels = owned->label_policy;
    return role;
}

// The label policy a table read whole as the Test set reads through: the
// trained run's. With none kept, the table's own policy stands only when its
// classes are the class numbers as they are (0..K-1), or only group rows
// (pair / triplet ids): texts or other numbers would be numbered from this
// table alone, not as the model learnt them (a Test table holding 2 and 3 of
// a 1..3 set would read 0 and 1), so they are refused.
const std::shared_ptr<const LabelPolicy>* WholeTableLabels(const TrainedRun* trained) {
    return trained ? &trained->labels : nullptr;
}

void RefuseOwnNumbering(const TestRoleBatcher& role, const std::string& table) {
    const auto& policy = role.labels;
    if (!policy || policy->classes.empty() || policy->num_classes == 0) return;
    std::string shown;
    for (size_t c = 0; c < policy->classes.size() && c < 4; ++c) shown += (c ? ", '" : "'") + policy->classes[c] + "'";
    if (policy->classes.size() > 4) shown += ", ...";
    throw std::runtime_error("the table '" + table + "' is read whole as the Test set, and its label column '" +
                             policy->column + "' holds classes that need numbering (" + shown +
                             "): they are numbered as the trained run's classes, and no trained run is kept with this "
                             "model. Test a model trained in this session, or label the rows with class numbers 0 to " +
                             std::to_string(policy->num_classes - 1));
}

// What a table gives a run whose Data Loader has pins with names: one batcher,
// its Train, Validation and Test rows by phase.
RoleBatchers PinsRoles(const TrainingConfiguration& run, const ArrowDataset& dataset, const std::string& label_column,
                       int batch_size) {
    RoleBatchers batchers;
    std::shared_ptr<PinsBatcher> pins =
        MakePinsBatcher(run, dataset.GetArrowTable(), label_column, batch_size, batchers.labels);
    if (!pins->HasPhase(BatcherPhase::Train)) throw std::runtime_error("the Data Split leaves no rows to train on");
    const bool dev = pins->HasPhase(BatcherPhase::Val), test = pins->HasPhase(BatcherPhase::Test);
    // The files the table names are the run's data too: a resume compares them.
    if (!run.loader_pins.pictures.empty() || !run.loader_pins.sounds.empty())
        batchers.folder_fingerprints = [pins, name = run.loader_pins.set_name] {
            return std::map<std::string, std::string>{{name, pins->FilesRead()}};
        };
    batchers.train = std::move(pins);
    if (run.prefetch_factor > 0)
        batchers.train = std::make_shared<PrefetchBatcher>(std::move(batchers.train),
                                                           static_cast<size_t>(run.prefetch_factor), "pins");
    if (dev) batchers.dev = batchers.train;
    if (test) batchers.test = batchers.train;
    return batchers;
}

// Rows kept together by another column are other Test rows: some of them were
// trained on.
void RequireTrainedGroups(const TrainingConfiguration& config, const TrainedRun* trained, bool whole) {
    if (!trained || whole || config.test_ratio <= 0.0f) return;
    const std::string change = SplitGroupChange(trained->config.dataset_roles.policy.group_column, config.dataset_roles.policy.group_column);
    if (!change.empty()) throw std::runtime_error(change);
}

// The same run's test rows, or with `whole` every row, read with what the
// trained run fitted on its Train rows (never fitted on the rows tested).
TestRoleBatcher PinsTestRole(const TrainingConfiguration& config, const ArrowDataset& dataset,
                             const std::string& label_column, int batch_size, bool whole, const TrainedRun* trained,
                             const std::function<bool()>& stopped) {
    TestRoleBatcher role;
    TrainingConfiguration run = config;
    // The files another table names lie beside that table, never beside the
    // trained one: where its own file is not known it must name them in whole.
    if (const auto file = whole ? GraphDatasetSourcePath(dataset.GetName()) : std::nullopt)
        run.loader_pins.folder = PathText(PathFromText(*file).parent_path());
    else if (whole && dataset.GetName() != run.loader_pins.set_name)
        run.loader_pins.folder.clear();
    const auto batcher = MakePinsBatcher(run, dataset.GetArrowTable(), label_column, batch_size, role.labels, whole,
                                         whole ? WholeTableLabels(trained) : nullptr);
    if (whole && !trained) RefuseOwnNumbering(role, dataset.GetName());
    if (!batcher->HasPhase(BatcherPhase::Test))
        throw std::runtime_error(whole ? "the test table has no rows" : "no test rows: the Data Split's Test ratio is 0");
    batcher->PrepareFittedSteps(trained ? trained->config.fitted_steps : config.fitted_steps, false, stopped);
    batcher->TellRun(run);
    if (!run.loader_pins.sounds.empty()) CheckTrainedRecordings(trained, run);
    batcher->SetPhase(BatcherPhase::Test);
    batcher->Reset();
    role.class_names = batcher->ClassNames();
    role.source_dataset = dataset.GetName();
    role.rows = batcher;
    return role;
}

}  // namespace

// The model's frozen vocabulary stays in the configuration: the caller
// compares it with the windows'.
TestRoleBatcher SequenceTestRole(SequenceArrowBatcherBuildResult&& built, bool whole) {
    if (!built.success()) throw std::runtime_error(built.error_message);
    built.batcher->SetPhase(whole ? BatcherPhase::Train : BatcherPhase::Test);
    built.batcher->Reset();
    TestRoleBatcher role;
    role.sequences = std::move(built.batcher);
    role.id_to_label = std::move(built.id_to_label);
    role.token_vocabulary = built.token_vocabulary_size;
    role.labels = std::move(built.labels);
    return role;
}

TestRoleBuilder ArrowTestRole(std::shared_ptr<ArrowDataset> dataset, std::string label_column, TestDatasetScope scope) {
    return [dataset, label_column, scope](TrainingConfiguration& config, int batch_size, const TrainedRun* trained,
                                          const std::function<bool()>& stopped) {
        if (!dataset) throw std::runtime_error("the test table is missing");
        const bool whole = scope == TestDatasetScope::EntireProvidedDataset;
        RequireTrainedGroups(config, trained, whole);
        const TrainingConfiguration build = whole ? WholeTableConfig(config) : config;
        if (!config.loader_pins.Empty())
            return PinsTestRole(build, *dataset, label_column, batch_size, whole, trained, stopped);
        if (config.sequence_batch.enabled)
            return SequenceTestRole(BuildSequenceBatcherFromArrowDataset(dataset, build, batch_size), whole);
        auto role = RoleFromBatcherSet(BuildArrowTrainingBatchers(build, dataset, label_column, batch_size,
                                                                  whole ? WholeTableLabels(trained) : nullptr),
                                       whole);
        if (whole && !trained) RefuseOwnNumbering(role, dataset->GetName());
        role.source_dataset = dataset->GetName();
        return role;
    };
}

TestRoleBuilder ParquetTestRole(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column,
                                TestDatasetScope scope) {
    return [dataset, label_column, scope](TrainingConfiguration& config, int batch_size, const TrainedRun* trained,
                                          const std::function<bool()>& /*stopped*/) {
        if (!dataset) throw std::runtime_error("the test file is missing");
        const bool whole = scope == TestDatasetScope::EntireProvidedDataset;
        RequireTrainedGroups(config, trained, whole);
        const TrainingConfiguration build = whole ? WholeTableConfig(config) : config;
        if (config.sequence_batch.enabled) {
            SequenceWindowSource source;
            source.file = dataset;
            return SequenceTestRole(BuildSequenceBatcherFromWindowSources(source, build, batch_size), whole);
        }
        auto role = RoleFromBatcherSet(BuildParquetTrainingBatchers(build, dataset, label_column, batch_size,
                                                                    whole ? WholeTableLabels(trained) : nullptr),
                                       whole);
        if (whole && !trained) RefuseOwnNumbering(role, dataset->GetName());
        role.source_dataset = dataset->GetName();
        return role;
    };
}

TestRoleBatcher TestRoleOf(const RoleBatchers& batchers) {
    TestRoleBatcher role;
    role.labels = batchers.labels;
    if (!batchers.test) return role;
    batchers.test->SetPhase(batchers.test_phase);
    batchers.test->Reset();
    role.rows = batchers.test;
    role.class_names = batchers.test->ClassNames();
    return role;
}

std::string TrainedGraphChange(const TrainingConfiguration& trained, const TrainingConfiguration& now) {
    // A sequence graph's width is its vocabulary, built when it trains (its
    // Run Test checks the vocabulary); its ignore_index is compared, since
    // the test windows are padded with the current one (TOFIX242 2.4f).
    if (trained.sequence_batch.enabled) {
        // A DPO run must still score the same pair objective. The reference
        // path can move, so check its payload identity when loading it.
        if (trained.loss_type == gui::NodeType::PreferencePairLoss ||
            now.loss_type == gui::NodeType::PreferencePairLoss) {
            if (trained.loss_type != now.loss_type)
                return "the loss changed between preference training and single-response training";
            const auto trained_beta = ResolveLossConfiguration(trained).beta;
            const auto current_beta = ResolveLossConfiguration(now).beta;
            if (trained_beta != current_beta)
                return "the preference loss beta changed since training";
        }
        const int was = RunIgnoreIndex(trained);
        const int is = RunIgnoreIndex(now);
        if (was != is)
            return "the ignore_index is now " + std::to_string(is) + "; the model trained with " + std::to_string(was);
        return {};
    }
    // A Data pin that lists its columns is read as the table's Data while the
    // table has them in the list's order, and as a part by name when it has not:
    // the same graph, compiled another way.
    if (const auto& learned = TrainedFeatureNames(trained); !learned.empty() && !trained.HasFields() && now.HasFields())
        for (const DataPin& pin : now.loader_pins.pins)
            if (learned == pin.columns)
                return "the table no longer has the columns of the pin '" + pin.name + "' in the order the pin lists them";
    // Every loss of the graph (TOFIX251 251.15), in the losses' order; one
    // loss is named "the loss" as before.
    const std::vector<CompiledLoss> trained_losses = RunLosses(trained);
    const std::vector<CompiledLoss> now_losses = RunLosses(now);
    const auto losses_words = [](size_t n) { return std::to_string(n) + (n == 1 ? " loss" : " losses"); };
    if (trained_losses.size() != now_losses.size())
        return "the graph now trains " + losses_words(now_losses.size()) + "; the model trained with " +
               losses_words(trained_losses.size());
    for (size_t i = 0; i < now_losses.size(); ++i) {
        const CompiledLoss& was = trained_losses[i];
        const CompiledLoss& is = now_losses[i];
        // "the loss's 'key'" with one loss; "the loss 'L1''s" would not read.
        const std::string loss = now_losses.size() > 1 ? "the loss '" + is.label + "': its" : std::string("the loss's");
        if (was.type != is.type)
            return now_losses.size() > 1
                       ? "the loss '" + is.label + "' is now a different loss; the model trained with '" + was.label +
                             "'"
                       : "the loss is now " + now.GetLossName() + "; the model trained with " + trained.GetLossName();
        if (was.TargetPart() != is.TargetPart()) {
            const auto named = [](const CompiledLoss& l) { return l.TargetPart().empty() ? std::string("the labels") : "the pin '" + l.TargetPart() + "'"; };
            return loss + " targets are now " + named(is) + "; the model learned " + named(was);
        }
        if (was.params == is.params) continue;
        for (const auto& [key, value] : was.params) {
            const auto it = is.params.find(key);
            if (it == is.params.end() || it->second != value)
                return loss + " '" + key + "' is now '" + (it == is.params.end() ? std::string() : it->second) +
                       "'; the model trained with '" + value + "'";
        }
        for (const auto& [key, value] : is.params)
            if (!was.params.count(key))
                return loss + " '" + key + "' is now '" + value + "'; the model trained without it";
    }
    if (trained.output_size != now.output_size)
        return "the model's output width is now " + std::to_string(now.output_size) + "; the model trained with " +
               std::to_string(trained.output_size);
    if (RunClassOutputs(trained) != RunClassOutputs(now))
        return "the model's class outputs (the One-Hot node's count) are now " + std::to_string(RunClassOutputs(now)) +
               "; the model trained with " + std::to_string(RunClassOutputs(trained));
    if (RunTargetForm(trained) != RunTargetForm(now))
        return "the targets the loss reads changed (a batch mix, or a Pair / Triplet Dataset Builder, was added or "
               "removed)";
    const auto& a = trained.preprocessing;
    const auto& b = now.preprocessing;
    if (a.has_normalization != b.has_normalization || a.norm_mean != b.norm_mean || a.norm_std != b.norm_std ||
        a.norm_channel_mean != b.norm_channel_mean || a.norm_channel_std != b.norm_channel_std)
        return "the Normalize node's settings changed";
    if (trained.HasFields() != now.HasFields() || PinsText(trained.loader_pins.pins) != PinsText(now.loader_pins.pins) ||
        ColumnTypesText(trained.loader_pins.column_types) != ColumnTypesText(now.loader_pins.column_types))
        return "the pins of the Data Loader, or the types of their columns, changed";
    if (ColumnReadingText(trained.loader_pins.readings) != ColumnReadingText(now.loader_pins.readings))
        return "how a column of the Data Input is read (a sample rate, lower case, what its numbers count) changed";
    for (const auto& [pin, was] : trained.loader_pins.pictures) {
        const PictureSteps* is = now.loader_pins.PicturesOf(pin);
        if (!is || was.size.target_width != is->size.target_width || was.size.target_height != is->size.target_height ||
            was.size.resize_mode != is->size.resize_mode ||
            ImageChangesKey(was.changes, was.cv_steps) != ImageChangesKey(is->changes, is->cv_steps))
            return "what is done to the pictures of the pin '" + pin + "' changed";
    }
    for (const auto& [pin, was] : trained.loader_pins.sounds) {
        const SoundSteps* is = now.loader_pins.SoundsOf(pin);
        if (!is) return "the sounds of the pin '" + pin + "' are no longer read";
        const auto was_read = PinAudioPreparation(trained, pin), is_read = PinAudioPreparation(now, pin);
        if (std::string change = AudioPreparationChange(*was_read, *is_read); !change.empty())
            return (trained.loader_pins.sounds.size() > 1 ? "for the pin '" + pin + "', " : std::string()) + change;
    }
    if (trained.excluded_feature_columns != now.excluded_feature_columns)
        return "the columns kept out of the features (the Data Input's roles, the Data Loader's Weight column) changed";
    const auto was_audio = RunAudioPreparation(trained), is_audio = RunAudioPreparation(now);
    if (was_audio && is_audio) return AudioPreparationChange(*was_audio, *is_audio);
    if (was_audio || is_audio)
        return was_audio ? "the model trained on audio, and this graph reads none"
                         : "this graph reads audio, and the model trained without it";
    return {};
}

void CheckTrainedRecordings(const TrainedRun* trained, const TrainingConfiguration& config) {
    const std::string changed = trained ? TrainedGraphChange(trained->config, config) : std::string();
    if (!changed.empty()) throw std::runtime_error("the recordings are not read as the model's were (" + changed + "); load them as they were, or train again");
}

std::string SplitGroupChange(const std::string& kept, const std::string& now) {
    if (kept == now) return {};
    const std::string was = kept.empty() ? "kept no column's rows together" : "kept each '" + kept + "' in one part";
    const std::string is = now.empty() ? "has no group column" : "keeps each '" + now + "' in one part";
    return "the model's Data Split " + was + ", and the Data Input now " + is +
           ": its test part would not be the one the model was kept from. Set the group column back and Apply, or "
           "train again";
}

std::string TakeTrainedSplit(const TrainingConfiguration& trained, TrainingConfiguration& config) {
    const SplitPolicy& was = trained.dataset_roles.policy;
    ResolvedDatasetPartitions& now = config.dataset_roles;
    SplitPolicy& policy = now.policy;
    // Stratified has no say where the rows of a group, or of a class, stay together.
    const auto by_class = [](const TrainingConfiguration& run) {
        return run.stratified && run.dataset_roles.policy.group_column.empty() && !run.dataset_roles.policy.whole_classes;
    };
    const bool other_groups = was.group_column != policy.group_column;
    std::string said;
    if (other_groups || trained.train_ratio != config.train_ratio || trained.val_ratio != config.val_ratio ||
        trained.test_ratio != config.test_ratio || by_class(trained) != by_class(config) || trained.split_seed != config.split_seed ||
        was.shuffle != policy.shuffle || was.whole_classes != policy.whole_classes || trained.excluded_files != config.excluded_files) {
        char numbers[80];
        std::snprintf(numbers, sizeof(numbers), "%.2f / %.2f / %.2f, seed %d", trained.train_ratio, trained.val_ratio, trained.test_ratio,
                      trained.split_seed);
        said = std::string("the Data Split changed since the model trained; testing the test part of the split it trained with (") + numbers +
               (!other_groups              ? ")"
                : was.group_column.empty() ? ", no rows kept together)"
                                           : ", the rows of each '" + was.group_column + "' in one part)");
    }
    config.train_ratio = trained.train_ratio;
    config.val_ratio = trained.val_ratio;
    config.test_ratio = trained.test_ratio;
    config.stratified = trained.stratified;
    config.split_seed = trained.split_seed;
    config.excluded_files = trained.excluded_files;
    policy.shuffle = was.shuffle;
    policy.whole_classes = was.whole_classes;
    if (other_groups) {
        policy.group_column.clear();
        now.manifest.group_column.clear();
        if (was.group_column.empty()) {  // as Compile has it without one
            policy.stratified = now.manifest.stratified = by_class(config) && now.train.storage_kind != DatasetStorageKind::DiskBackedParquet;
            policy.method = now.manifest.split_method = policy.stratified ? PartitionSplitMethod::Stratified : PartitionSplitMethod::Random;
        }
        SetSplitGroupColumn(now, was.group_column);
    }
    return said;
}

TrainingRecipe FailedTrainingRecipe(std::string error) {
    TrainingRecipe recipe;
    recipe.error = std::move(error);
    return recipe;
}

TrainingRecipe MakeTrainingRecipe(
    std::string task_name, std::string start_message,
    std::function<std::unique_ptr<TrainingExecutor>(TrainingConfiguration, int, std::string&)> make,
    TestRoleBuilder make_test) {
    TrainingRecipe recipe;
    recipe.task_name = std::move(task_name);
    recipe.start_message = std::move(start_message);
    recipe.make = [make = std::move(make)](TrainingConfiguration config, int batch_size, std::string& error) {
        NormalizeTrainingNumWorkers(config);
        return make(std::move(config), batch_size, error);
    };
    if (make_test) {
        recipe.make_test = [make_test = std::move(make_test)](TrainingConfiguration& config, int batch_size,
                                                              const TrainedRun* trained,
                                                              const std::function<bool()>& stopped) {
            NormalizeTrainingNumWorkers(config);
            return make_test(config, batch_size, trained, stopped);
        };
    }
    return recipe;
}

TrainingRecipe ArrowTrainingRecipe(std::shared_ptr<ArrowDataset> dataset, std::string label_column) {
    if (!dataset) return FailedTrainingRecipe("the Arrow dataset is missing");
    auto recipe = MakeTrainingRecipe(
        "Training Model (Arrow)", "Training from Arrow Dataset",
        [dataset, label_column](TrainingConfiguration config, int,
                                std::string& error) -> std::unique_ptr<TrainingExecutor> {
            if (!config.loader_pins.Empty())
                return std::make_unique<TrainingExecutor>(
                    std::move(config),
                    RunBatchers::RolesFrom([dataset, label_column](const TrainingConfiguration& run, int batch_size) {
                        return PinsRoles(run, *dataset, label_column, batch_size);
                    }));
            if (!ResolveTableInputSize(config, dataset->GetSchema(), label_column, dataset->GetNumRows(),
                                       dataset->GetNumColumns(), "Arrow", error))
                return nullptr;
            return std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::Table(dataset, label_column));
        },
        ArrowTestRole(dataset, label_column));
    recipe.replay_inputs.push_back({{}, "train", label_column, dataset, {}});
    return recipe;
}

TrainingRecipe ParquetTrainingRecipe(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column) {
    if (!dataset) return FailedTrainingRecipe("the Parquet dataset is missing");
    auto recipe = MakeTrainingRecipe(
        "Training Model (Parquet)", "Training from Parquet-backed Dataset",
        [dataset, label_column](TrainingConfiguration config, int,
                                std::string& error) -> std::unique_ptr<TrainingExecutor> {
            // Column counts come from the cached schema: metadata, not a disk read.
            if (!ResolveTableInputSize(config, dataset->GetSchema(), label_column, dataset->GetNumRows(),
                                       dataset->GetNumColumns(), "Parquet", error))
                return nullptr;
            return std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::Table(dataset, label_column));
        },
        ParquetTestRole(dataset, label_column));
    recipe.replay_inputs.push_back({{}, "train", label_column, {}, dataset});
    return recipe;
}

TrainingRecipe ResolvedBatchersTrainingRecipe(ResolvedBatchersBuilder build, std::string task_name,
                                              std::string start_message) {
    if (!build) return FailedTrainingRecipe("no batcher builder");
    return MakeTrainingRecipe(
        std::move(task_name), std::move(start_message),
        [build](TrainingConfiguration config, int batch_size, std::string& error) -> std::unique_ptr<TrainingExecutor> {
            RoleBatchers batchers;
            if (!build(config, batch_size, batchers, error)) return nullptr;
            if (!batchers.train) {
                error = "there is no training data";
                return nullptr;
            }
            return std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::Roles(std::move(batchers)));
        },
        // Its label policy comes from the Train rows, as training made it; Run
        // Test compares it with the trained run's.
        [build](TrainingConfiguration& config, int batch_size, const TrainedRun*, const std::function<bool()>&) {
            RoleBatchers batchers;
            std::string error;
            if (!build(config, batch_size, batchers, error)) throw std::runtime_error(error);
            auto role = TestRoleOf(batchers);
            // The rows' table: a supplied Test dataset read whole, else the
            // training table whose test part (or joined Test rows) it is.
            const auto& roles = config.dataset_roles;
            const bool own_table = roles.test.IsSupplied() && !roles.test.joined_to_training;
            role.source_dataset = own_table ? roles.test.dataset_name
                                            : (roles.train.IsSupplied() ? roles.train.dataset_name : config.dataset_name);
            return role;
        });
}

TrainingRecipe SequenceTrainingRecipe(SequenceBatcherBuilder build, TestRoleBuilder make_test) {
    if (!build) return FailedTrainingRecipe("no sequence batcher builder");
    return MakeTrainingRecipe(
        "Training Model (Sequence)", "Training from sequence dataset",
        [build](TrainingConfiguration config, int batch_size, std::string& error) -> std::unique_ptr<TrainingExecutor> {
            std::unique_ptr<IBatcher> batcher;
            std::vector<std::string> id_to_label;
            if (!build(config, batch_size, batcher, id_to_label, error)) return nullptr;
            if (!batcher) {
                error = "the sequence batcher is missing";
                return nullptr;
            }
            return std::make_unique<TrainingExecutor>(std::move(config),
                                                      RunBatchers::Sequence(std::move(batcher), std::move(id_to_label)));
        },
        std::move(make_test));
}

}  // namespace cyxwiz
