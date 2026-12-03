#include "training_recipe.h"

#include "arrow_dataset.h"
#include "label_column_resolver.h"
#include "parquet_backed_dataset.h"
#include "sequence_arrow_batcher.h"
#include "training_batcher_setup.h"
#include "worker_defaults.h"

#include <spdlog/spdlog.h>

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
    if (IBatcher* chosen = whole ? owned->train : owned->test) role.rows = std::shared_ptr<IBatcher>(owned, chosen);
    role.class_names = owned->label_classes;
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
    return role;
}

TestRoleBuilder ArrowTestRole(std::shared_ptr<ArrowDataset> dataset, std::string label_column, TestDatasetScope scope) {
    return [dataset, label_column, scope](TrainingConfiguration& config, int batch_size) {
        if (!dataset) throw std::runtime_error("the test table is missing");
        const bool whole = scope == TestDatasetScope::EntireProvidedDataset;
        const TrainingConfiguration build = whole ? WholeTableConfig(config) : config;
        if (config.sequence_batch.enabled)
            return SequenceTestRole(BuildSequenceBatcherFromArrowDataset(dataset, build, batch_size), whole);
        auto role = RoleFromBatcherSet(BuildArrowTrainingBatchers(build, dataset, label_column, batch_size), whole);
        role.source_dataset = dataset->GetName();
        return role;
    };
}

TestRoleBuilder ParquetTestRole(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column,
                                TestDatasetScope scope) {
    return [dataset, label_column, scope](TrainingConfiguration& config, int batch_size) {
        if (!dataset) throw std::runtime_error("the test file is missing");
        const bool whole = scope == TestDatasetScope::EntireProvidedDataset;
        const TrainingConfiguration build = whole ? WholeTableConfig(config) : config;
        if (config.sequence_batch.enabled) {
            SequenceWindowSource source;
            source.file = dataset;
            return SequenceTestRole(BuildSequenceBatcherFromWindowSources(source, build, batch_size), whole);
        }
        auto role = RoleFromBatcherSet(BuildParquetTrainingBatchers(build, dataset, label_column, batch_size), whole);
        role.source_dataset = dataset->GetName();
        return role;
    };
}

TestRoleBatcher TestRoleOf(const RoleBatchers& batchers) {
    TestRoleBatcher role;
    if (!batchers.test) return role;
    batchers.test->SetPhase(batchers.test_phase);
    batchers.test->Reset();
    role.rows = batchers.test;
    role.class_names = batchers.test->ClassNames();
    return role;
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
        recipe.make_test = [make_test = std::move(make_test)](TrainingConfiguration& config, int batch_size) {
            NormalizeTrainingNumWorkers(config);
            return make_test(config, batch_size);
        };
    }
    return recipe;
}

TrainingRecipe ArrowTrainingRecipe(std::shared_ptr<ArrowDataset> dataset, std::string label_column) {
    if (!dataset) return FailedTrainingRecipe("the Arrow dataset is missing");
    return MakeTrainingRecipe(
        "Training Model (Arrow)", "Training from Arrow Dataset",
        [dataset, label_column](TrainingConfiguration config, int,
                                std::string& error) -> std::unique_ptr<TrainingExecutor> {
            if (!ResolveTableInputSize(config, dataset->GetSchema(), label_column, dataset->GetNumRows(),
                                       dataset->GetNumColumns(), "Arrow", error))
                return nullptr;
            return std::make_unique<TrainingExecutor>(std::move(config), RunBatchers::Table(dataset, label_column));
        },
        ArrowTestRole(dataset, label_column));
}

TrainingRecipe ParquetTrainingRecipe(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column) {
    if (!dataset) return FailedTrainingRecipe("the Parquet dataset is missing");
    return MakeTrainingRecipe(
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
        [build](TrainingConfiguration& config, int batch_size) {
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
            std::unique_ptr<ISequenceBatcher> batcher;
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
