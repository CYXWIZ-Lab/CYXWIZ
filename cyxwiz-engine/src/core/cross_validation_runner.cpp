#include "cross_validation_runner.h"

#include "arrow_dataset.h"
#include "cross_validation_folds.h"
#include "data_registry.h"
#include "graph_topology_utils.h"
#include "label_policy.h"
#include "prepared_data_cache.h"
#include "run_resolver.h"
#include "split_partitioning.h"
#include "test_dataset_selection.h"
#include "test_executor.h"
#include "training_batcher_setup.h"
#include "training_executor.h"
#include "training_input_graph.h"
#include "cyxwiz/portable_random.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <random>

namespace cyxwiz {

namespace {

constexpr const char* kTrainName = "cross_validation_train";
constexpr const char* kHeldOutName = "cross_validation_held_out";

std::shared_ptr<arrow::Table> TakeRows(const std::shared_ptr<arrow::Table>& table, const std::vector<int64_t>& rows,
                                       std::string& error) {
    arrow::Int64Builder builder;
    if (!builder.AppendValues(rows).ok()) {
        error = "cannot list the fold's rows";
        return nullptr;
    }
    std::shared_ptr<arrow::Array> indices;
    if (!builder.Finish(&indices).ok()) {
        error = "cannot list the fold's rows";
        return nullptr;
    }
    auto taken = arrow::compute::Take(arrow::Datum(table), arrow::Datum(indices));
    if (!taken.ok()) {
        error = "cannot take the fold's rows: " + taken.status().ToString();
        return nullptr;
    }
    return taken->table();
}

CrossValidationScores ScoresFrom(const TestingMetrics& m) {
    CrossValidationScores s;
    s.accuracy = m.test_accuracy;
    s.macro_f1 = m.macro_f1;
    s.loss = m.test_loss;
    s.mae = m.test_mae;
    s.rmse = m.test_rmse;
    s.r2 = RegressionRSquared(m);
    return s;
}

// The graph's test rows: what the Engine's own test batcher reads from the
// table under the graph's split (none when the graph has no test share or a
// separate Test input). False with `error` when the split cannot be made.
bool GraphTestRows(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                   const std::string& label_column, int batch_size, std::vector<char>& is_test, std::string& error) {
    // A graph without a Data Split has a test share too (the default shares,
    // by the shared split rule); a time series only from its own split.
    const bool splits = config.has_data_split || !config.is_time_series;
    if (config.dataset_roles.test.IsSupplied() || !splits || config.test_ratio <= 0.0f) return true;
    TrainingConfiguration split = config;
    split.prefetch_factor = 0;
    TrainingBatcherSet batchers;
    try {
        batchers = BuildArrowTrainingBatchers(split, dataset, label_column, batch_size);
    } catch (const std::exception& e) {
        error = std::string("the graph's test rows could not be read: ") + e.what();
        return false;
    }
    if (!batchers.test || batchers.test->GetNumSamples() == 0) return true;
    batchers.test->Reset();
    while (!batchers.test->IsEpochComplete()) {
        const Batch batch = batchers.test->GetNextBatch();
        if (!batch.IsValid()) break;
        if (batch.row_ids.size() != batch.size) {
            error = "the test batcher does not say which rows it reads, so the graph's test rows cannot be left out";
            return false;
        }
        for (const int64_t row : batch.row_ids)
            if (row >= 0 && static_cast<size_t>(row) < is_test.size()) is_test[static_cast<size_t>(row)] = 1;
    }
    return true;
}

// How each fold gets its table: the graph's data steps before the Data Split
// run again with the fold's marks (`run`), or the prepared table in memory
// is marked.
struct FoldSteps {
    bool run = false;
    int feeder = -1;
    TrainingSplitPolicy policy;  // the graph's split with the fold block; the fold is set per training
};

// The steps run again when the graph has data steps before its Data Split
// that the pipeline run makes (owner D9: whichever steps they are, since a
// step that learns and is missed would leak without a word). A time series
// is marked by its own split, and a path the pipeline run cannot make
// (images) is prepared by training: their table is folded as it is. False
// with `error` when the steps cannot run per fold.
bool FoldStepsOf(const TrainingConfiguration& config, const CrossValidationGraph* graph, const std::string& label_column,
                 bool stratify, const FoldPlanSettings& plan, FoldSteps& steps, std::string& error) {
    if (!graph || config.is_time_series) return true;
    const int feeder = TrainingInputFeeder(graph->nodes, graph->links);
    const gui::MLNode* fed = training_input::FindNode(graph->nodes, feeder);
    if (!fed || training_input::IsSource(*fed)) return true;
    const auto ancestors = CollectAncestorNodeIds(feeder, graph->links);
    size_t sources = 0;
    for (const auto& node : graph->nodes)
        if (training_input::IsSource(node) && ancestors.count(node.id)) ++sources;
    if (sources > 1) {
        error = "cross-validation runs the data steps before the Data Split again for each fold, from the training "
                "input's rows, and these steps read more than one Data Input: join the tables into one input first";
        return false;
    }
    if (!ComputePreparedDataKey(graph->nodes, graph->links, feeder, DataRegistry::Instance(), graph->roots.project).table_path)
        return true;
    // The graph's own split (the rows the pipeline run marks), else the one
    // training applies to the table (no Data Split, or one that neither
    // shuffles nor stratifies).
    TrainingSplitPolicy policy;
    if (const auto own = TrainingSplitPolicyOf(graph->nodes, graph->links)) {
        policy = *own;
    } else {
        policy.label_column = label_column;
        policy.train = config.train_ratio;
        policy.val = config.val_ratio;
        policy.test = config.test_ratio;
        policy.seed = static_cast<uint32_t>(std::max(0, config.split_seed));
        policy.stratified = config.stratified;
        policy.shuffle = config.dataset_roles.policy.shuffle;
        policy.continuous_target = UsesValueTargets(config);
    }
    // A separate Test input stays out of every fold (owner D10).
    policy.test_input = -1;
    policy.validation_input = -1;
    policy.validation_label_column.clear();
    policy.test_label_column.clear();
    TrainingSplitFold fold;
    fold.folds = plan.folds;
    fold.seed = plan.seed;
    fold.stratify_column = stratify ? policy.label_column : std::string();
    fold.validation_share = plan.validation_share;
    fold.given_folds = plan.given_folds;
    policy.fold = std::move(fold);
    steps.run = true;
    steps.feeder = feeder;
    steps.policy = std::move(policy);
    return true;
}

// A fold run's table leaves the registry with the fold.
struct RegisteredUntilEnd {
    std::string name;
    ~RegisteredUntilEnd() {
        if (!name.empty()) DataRegistry::Instance().UnregisterTabularDataset(name);
    }
};

}  // namespace

CrossValidationOutcome RunCrossValidation(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                                         const std::string& label_column, int epochs, int batch_size,
                                         const CrossValidationSettings& settings, const CrossValidationCallbacks& callbacks,
                                         const CrossValidationGraph* graph) {
    const auto start = std::chrono::steady_clock::now();
    CrossValidationOutcome result;
    result.target = label_column;
    result.folds = settings.folds;
    const auto fail = [&result](std::string why) {
        result.error = std::move(why);
        result.ok = false;
        return result;
    };
    // A paired speech set (TOFIX251 251.13) has no table: its parts leave by
    // its Data Loader's named pins (251.13b), which the folds do not read.
    if (config.HasFields())
        return fail("'" + config.dataset_name + "' is paired speech, given on its Data Loader's named pins, and "
                    "cross-validation folds the rows of a prepared table: train it with Train and its Data Split");
    if (!dataset || !dataset->GetArrowTable()) return fail("the prepared table is not in memory");
    if (config.sequence_batch.enabled)
        return fail("cross-validation trains tables of rows; token and sequence graphs are not supported yet");
    if (settings.folds < 2 || settings.folds > 20) return fail("folds must be 2 to 20");
    for (const double share : settings.train_shares)
        if (!(share > 0.0 && share <= 1.0)) return fail("each share of the training rows must be above 0 and at most 1");
    epochs = std::max(1, epochs);
    batch_size = std::max(1, batch_size);
    // A time-to-event graph (Cox Loss) is scored by its C-index, which the
    // folds' table and views do not hold yet (TOFIX269 follow-up).
    if (UsesTimeToEventTargets(config))
        return fail("cross-validation scores accuracy or MAE; a time-to-event graph (Cox Loss) is scored by its "
                    "C-index, which cross-validation does not report yet. Train it with a Data Split and read the "
                    "validation C-index on the Training Dashboard");
    result.regression = UsesContinuousTargetMetrics(config);
    // Each fold carves its own parts from the training rows (owner D10).
    if (config.dataset_roles.dev.IsSupplied())
        return fail("cross-validation carves each fold's rows from the training rows, and this Data Split takes a "
                    "separate Validation input: remove that input to cross-validate the graph (a separate Test input "
                    "may stay; it is left out of the folds)");

    std::shared_ptr<arrow::Table> table = dataset->GetArrowTable();
    if (!table->GetColumnByName(label_column)) return fail("the target column '" + label_column + "' is not in the prepared table");
    // The classes numbered once over the whole table by the run's label
    // policy (texts, or numbers it renumbers), so every fold numbers them
    // alike, whichever rows its Train part has.
    std::shared_ptr<const LabelPolicy> classes;
    try {
        if (const auto policy = TableLabelPolicy(config, table, label_column); policy && !policy->classes.empty()) {
            auto numbered = WithClassColumn(table, *policy);
            if (!numbered.ok())
                return fail("cannot number the classes of '" + label_column + "': " + numbered.status().ToString());
            table = *numbered;
            result.class_names = policy->classes;
            classes = policy;
        }
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    const auto all = std::make_shared<ArrowDataset>(table, dataset->GetName());
    const size_t n = static_cast<size_t>(table->num_rows());

    // The rows used: the table less the graph's test rows.
    std::vector<char> is_test(n, 0);
    std::string error;
    if (!GraphTestRows(config, all, label_column, batch_size, is_test, error)) return fail(error);
    const size_t used = static_cast<size_t>(std::count(is_test.begin(), is_test.end(), char{0}));
    result.rows = static_cast<int64_t>(used);
    result.test_rows_left_out = static_cast<int64_t>(n - used);
    if (used < static_cast<size_t>(settings.folds) * 2)
        return fail(std::to_string(used) + " rows are too few for " + std::to_string(settings.folds) + " folds");

    // The fold plan: given folds, folds that keep each class's share, or
    // shuffled ones.
    const bool stratify = !result.regression && settings.stratified;
    FoldPlanSettings plan;
    plan.folds = settings.folds;
    plan.seed = settings.seed;
    plan.given_folds = settings.fold_of_row;
    FoldSteps steps;
    if (!FoldStepsOf(config, graph, label_column, stratify, plan, steps, error)) return fail(error);

    // Without steps to run again: the folds of the table in memory.
    std::vector<int> strata, fold_of_row;
    std::vector<std::vector<int64_t>> fold_rows(static_cast<size_t>(settings.folds));
    if (!steps.run) {
        if (stratify) {
            auto read = StrataOfColumn(table, label_column);
            if (!read.ok()) return fail("the classes of '" + label_column + "' cannot be read: " + read.status().ToString());
            strata = std::move(*read);
        }
        fold_of_row = FoldOfRows(is_test, strata, plan, 0, error);
        if (fold_of_row.empty()) return fail(error);
        for (size_t row = 0; row < n; ++row)
            if (fold_of_row[row] >= 0) fold_rows[static_cast<size_t>(fold_of_row[row])].push_back(static_cast<int64_t>(row));
    }

    const std::vector<double> shares = settings.train_shares.empty() ? std::vector<double>{1.0} : settings.train_shares;
    const bool curve = !settings.train_shares.empty();
    const int runs = static_cast<int>(shares.size()) * settings.folds;

    // Checkpoints of the folds go to a scratch folder that is removed after.
    static std::atomic<uint64_t> next{0};
    const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "cyxwiz_cross_validation" / std::to_string(++next);
    struct RemoveAfter {
        std::filesystem::path path;
        ~RemoveAfter() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } remove_after{scratch};

    int run_number = 0;
    for (const double share : shares) {
        for (int k = 0; k < settings.folds; ++k) {
            ++run_number;
            const auto run_start = std::chrono::steady_clock::now();
            CrossValidationProgress progress{run_number, runs, k + 1, settings.folds, share, 0, epochs, result.regression};
            if (callbacks.on_progress) callbacks.on_progress(progress);

            // The fold's rows and each one's mark (0 training, 1 validation, 2
            // held out): its data steps run again with its marks, or the table
            // in memory marked by the plan.
            std::shared_ptr<arrow::Table> fold_table = table;
            std::vector<int8_t> marks;
            std::vector<int64_t> training, held_out;
            // The fold's step files leave with the fold (after its table is
            // unregistered), not only with the run.
            RemoveAfter fold_step_files;
            RegisteredUntilEnd made_here;
            if (steps.run) {
                StepRunOverride run_override{steps.policy, scratch / ("steps_" + std::to_string(run_number))};
                fold_step_files.path = run_override.scratch;
                run_override.policy.fold->fold = k;
                const PreparedStepResult prepared =
                    PrepareStepResult(graph->nodes, graph->links, steps.feeder, DataRegistry::Instance(), graph->roots,
                                      MaterializationCacheConfig{}, callbacks.should_cancel, {}, nullptr, &run_override);
                if (prepared.ran && prepared.ok) made_here.name = prepared.dataset;
                if (prepared.cancelled) {
                    result.cancelled = true;
                    return fail("cancelled");
                }
                if (!prepared.ok)
                    return fail("fold " + std::to_string(k + 1) + ": the data steps before the Data Split failed: " + prepared.error);
                const auto made = DataRegistry::Instance().GetArrowDataset(prepared.dataset);
                if (!made || !made->GetArrowTable())
                    return fail("fold " + std::to_string(k + 1) + ": the data steps' table is kept on disk, and "
                                "cross-validation reads it from memory. Raise the data budget (Preferences) or use fewer rows.");
                fold_table = made->GetArrowTable();
                if (!fold_table->GetColumnByName(label_column))
                    return fail("fold " + std::to_string(k + 1) + ": the target column '" + label_column + "' is not in the data steps' table");
                // Its classes numbered as the whole table's, so every fold
                // names them alike.
                if (classes) {
                    auto numbered = WithClassColumn(fold_table, *classes);
                    if (!numbered.ok())
                        return fail("fold " + std::to_string(k + 1) + ": cannot number the classes of '" + label_column + "': " +
                                    numbered.status().ToString());
                    fold_table = *numbered;
                }
                marks = PartitionValues(fold_table);
                if (marks.size() != static_cast<size_t>(fold_table->num_rows()))
                    return fail("fold " + std::to_string(k + 1) + ": the data steps' table has lost the fold's marks");
                for (size_t row = 0; row < marks.size(); ++row) {
                    if (marks[row] == kFoldHeldOut) held_out.push_back(static_cast<int64_t>(row));
                    else if (marks[row] == kFoldTrain || marks[row] == kFoldValidation) training.push_back(static_cast<int64_t>(row));
                }
            } else {
                marks = FoldMarks(fold_of_row, strata, plan, 0, k);
                held_out = fold_rows[static_cast<size_t>(k)];
                for (int j = 0; j < settings.folds; ++j)
                    if (j != k) training.insert(training.end(), fold_rows[static_cast<size_t>(j)].begin(), fold_rows[static_cast<size_t>(j)].end());
            }
            if (training.empty() || held_out.empty())
                return fail("fold " + std::to_string(k + 1) + " has no rows to " + (training.empty() ? "train on" : "score"));
            if (share < 1.0) {
                std::mt19937 rng(settings.seed + static_cast<uint32_t>(k) * 1009u + static_cast<uint32_t>(std::lround(share * 1000.0)));
                cyxwiz::portable::Shuffle(training.begin(), training.end(), rng);
                training.resize(std::max<size_t>(1, static_cast<size_t>(std::lround(share * static_cast<double>(training.size())))));
            }
            std::sort(training.begin(), training.end());
            // The training rows keep their marks, so the Train batcher reads
            // every row marked 0 (whatever the steps marked before); the
            // held-out rows are scored whole, without marks.
            std::vector<int8_t> training_marks;
            training_marks.reserve(training.size());
            for (const int64_t row : training) training_marks.push_back(marks[static_cast<size_t>(row)]);
            auto train_table = TakeRows(fold_table, training, error);
            auto held_table = train_table ? TakeRows(fold_table, held_out, error) : nullptr;
            if (!train_table || !held_table) return fail(error);
            {
                auto marked = split_partition_detail::AppendPartitionColumn(train_table, training_marks);
                if (!marked.ok()) return fail("cannot mark the fold's training rows: " + marked.status().ToString());
                train_table = *marked;
                if (const int at = held_table->schema()->GetFieldIndex(kSplitPartitionColumn); at >= 0) {
                    auto unmarked = held_table->RemoveColumn(at);
                    if (!unmarked.ok()) return fail("cannot take the fold's held-out rows: " + unmarked.status().ToString());
                    held_table = *unmarked;
                }
            }
            const auto train_data = std::make_shared<ArrowDataset>(train_table, kTrainName);
            const auto val_data = std::make_shared<ArrowDataset>(held_table, kHeldOutName);

            // The graph's configuration with this fold's marked training rows
            // as its one table; trained for its epochs, scored at the last one
            // (no validation part: early stopping and the best-epoch restore
            // would pick the epoch by the fold being scored).
            TrainingConfiguration fold = config;
            fold.dataset_roles.train.dataset_name = kTrainName;
            fold.dataset_roles.train.label_column = label_column;
            fold.dataset_roles.dev = {};
            fold.dataset_roles.test = {};
            fold.dataset_roles.policy.train_ratio = 1.0f;
            fold.dataset_roles.policy.dev_ratio = 0.0f;
            fold.dataset_roles.policy.test_ratio = 0.0f;
            fold.train_ratio = 1.0f;
            fold.val_ratio = 0.0f;
            fold.test_ratio = 0.0f;
            fold.early_stopping_patience = 0;
            fold.save_best_checkpoint = false;
            fold.checkpoint_dir = scratch.string();
            fold.epochs = epochs;
            fold.dataset_name = kTrainName;
            // The fold's run is made as every run is (run_resolver.h), from its
            // one marked table.
            RunDatasets tables;
            tables.arrow = [&train_data](const std::string& name) -> std::shared_ptr<ArrowDataset> {
                return name == kTrainName ? train_data : nullptr;
            };
            const TrainingRecipe recipe = ResolveRun(fold, tables);
            std::string made_error = recipe.error;
            const std::unique_ptr<TrainingExecutor> made =
                recipe ? recipe.make(fold, batch_size, made_error) : nullptr;
            if (!made) return fail("fold " + std::to_string(k + 1) + ": " + made_error);
            TrainingExecutor& executor = *made;
            bool cancelled = false;
            const BatchCallback on_batch = [&](int, int, int, float, float) {
                if (!cancelled && callbacks.should_cancel && callbacks.should_cancel()) {
                    cancelled = true;
                    executor.Stop();
                }
            };
            // Cancel also ends a wait for another training run's GPU (no batch runs meanwhile)
            // and the tab says why it waits
            executor.SetGpuWaitHooks({[&](const std::string& reason) {
                                          progress.waiting = reason;
                                          if (callbacks.on_progress) callbacks.on_progress(progress);
                                      },
                                      [&]() {
                                          if (callbacks.should_cancel && callbacks.should_cancel()) cancelled = true;
                                          return cancelled;
                                      }});
            const EpochCallback on_epoch = [&](int epoch, float, float, float, float, float) {
                progress.epoch = epoch;  // the executor numbers epochs from 1
                if (callbacks.on_progress) callbacks.on_progress(progress);
            };
            try {
                executor.Train(epochs, batch_size, on_batch, on_epoch);
            } catch (const std::exception& e) {
                return fail("fold " + std::to_string(k + 1) + ": training failed: " + e.what());
            }
            if (cancelled) {
                result.cancelled = true;
                return fail("cancelled");
            }
            const TrainingMetrics trained = executor.GetMetrics();
            if (trained.terminal_status == "failed")
                return fail("fold " + std::to_string(k + 1) + ": " +
                            (trained.terminal_reason.empty() ? std::string("training failed") : trained.terminal_reason));
            std::shared_ptr<IExecutableModel> model = executor.ReleaseModel();
            if (!model) return fail("fold " + std::to_string(k + 1) + ": training gave no model");
            // The fold is scored with the run it trained in: its classes and
            // the loss's class weights worked out from this fold's Train rows
            // (class_weight=balanced), which the graph's configuration does
            // not hold (TOFIX242 2.4e).
            const TrainedRun trained_run{executor.GetConfig(), executor.GetLabelPolicy()};

            int64_t scored_rows = 0;
            const auto score = [&](const std::shared_ptr<ArrowDataset>& rows, CrossValidationScores& out) {
                TestExecutor tester(fold, rows, label_column, TestDatasetScope::EntireProvidedDataset);
                tester.SetModel(model);
                tester.SetTrainedRun(trained_run);
                tester.Test(batch_size);
                const TestingMetrics m = tester.GetMetrics();
                if (!m.is_complete) {
                    error = "fold " + std::to_string(k + 1) + ": scoring failed: " + m.status_message;
                    return false;
                }
                out = ScoresFrom(m);
                scored_rows = m.total_samples;
                return true;
            };
            CrossValidationRun run;
            run.fold = k + 1;
            run.share = share;
            run.train_rows = static_cast<int64_t>(training.size());
            run.val_rows = static_cast<int64_t>(held_out.size());
            run.epochs = trained.current_epoch > 0 ? trained.current_epoch : epochs;
            if (!score(val_data, run.val)) return fail(error);
            if (callbacks.on_fold_data)
                callbacks.on_fold_data({run.fold, share, train_table, held_table,
                                        static_cast<int64_t>(trained.train_sample_count), scored_rows});
            if (curve && !score(train_data, run.train)) return fail(error);
            run.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
            spdlog::info("Cross-validation fold {} of {} (share {:.2f}): {} training rows, {} validation rows, {} {:.4f}",
                         run.fold, settings.folds, share, run.train_rows, run.val_rows, result.regression ? "MAE" : "accuracy",
                         result.regression ? run.val.mae : run.val.accuracy);
            if (callbacks.on_run) callbacks.on_run(run);
            result.runs.push_back(run);
        }
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.ok = true;
    return result;
}

std::shared_ptr<arrow::Table> CrossValidationTable(const CrossValidationOutcome& o) {
    const bool curve = std::any_of(o.runs.begin(), o.runs.end(), [](const CrossValidationRun& r) { return r.share < 1.0 - 1e-9; });
    arrow::Int64Builder fold, train_rows, val_rows, epochs;
    arrow::DoubleBuilder share, seconds;
    arrow::DoubleBuilder val[3], train[3];
    const auto three = [&o](const CrossValidationScores& s) {
        return o.regression ? std::array<double, 3>{s.mae, s.rmse, s.r2} : std::array<double, 3>{s.accuracy, s.macro_f1, s.loss};
    };
    for (const auto& r : o.runs) {
        if (!fold.Append(r.fold).ok() || !share.Append(r.share).ok() || !train_rows.Append(r.train_rows).ok() ||
            !val_rows.Append(r.val_rows).ok() || !epochs.Append(r.epochs).ok() || !seconds.Append(r.seconds).ok())
            return nullptr;
        const auto v = three(r.val), t = three(r.train);
        for (size_t i = 0; i < 3; ++i)
            if (!val[i].Append(v[i]).ok() || (curve && !train[i].Append(t[i]).ok())) return nullptr;
    }
    const char* names[3] = {o.regression ? "mae" : "accuracy", o.regression ? "rmse" : "macro_f1", o.regression ? "r2" : "loss"};
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    const auto add = [&](const std::string& name, const std::shared_ptr<arrow::DataType>& type, arrow::ArrayBuilder& builder) {
        std::shared_ptr<arrow::Array> array;
        if (!builder.Finish(&array).ok()) return false;
        fields.push_back(arrow::field(name, type));
        arrays.push_back(array);
        return true;
    };
    bool ok = add("fold", arrow::int64(), fold) && add("share", arrow::float64(), share) && add("train_rows", arrow::int64(), train_rows) &&
              add("val_rows", arrow::int64(), val_rows);
    for (size_t i = 0; i < 3 && ok; ++i) ok = add(std::string("val_") + names[i], arrow::float64(), val[i]);
    for (size_t i = 0; i < 3 && ok && curve; ++i) ok = add(std::string("train_") + names[i], arrow::float64(), train[i]);
    ok = ok && add("epochs", arrow::int64(), epochs) && add("seconds", arrow::float64(), seconds);
    return ok ? arrow::Table::Make(arrow::schema(fields), arrays) : nullptr;
}

ScoreSummary SummariseRuns(const std::vector<CrossValidationRun>& runs, double share,
                           double (*pick)(const CrossValidationRun&)) {
    ScoreSummary s;
    std::vector<double> values;
    for (const auto& run : runs)
        if (std::abs(run.share - share) < 1e-9) values.push_back(pick(run));
    s.count = static_cast<int>(values.size());
    if (values.empty()) return s;
    s.mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
    double squares = 0.0;
    for (const double v : values) squares += (v - s.mean) * (v - s.mean);
    s.sd = values.size() > 1 ? std::sqrt(squares / static_cast<double>(values.size() - 1)) : 0.0;
    s.low = *std::min_element(values.begin(), values.end());
    s.high = *std::max_element(values.begin(), values.end());
    return s;
}

}  // namespace cyxwiz
