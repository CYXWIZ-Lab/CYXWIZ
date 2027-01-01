#include "cross_validation_runner.h"

#include "arrow_dataset.h"
#include "concordance_collector.h"
#include "cox_model.h"
#include "cross_validation_folds.h"
#include "data_registry.h"
#include "graph_topology_utils.h"
#include "label_policy.h"
#include "normalize_from_training.h"
#include "prepared_data_cache.h"
#include "run_notes.h"
#include "run_resolver.h"
#include "scratch_folder.h"
#include "split_partitioning.h"
#include "test_dataset_selection.h"
#include "test_executor.h"
#include "test_predictions_metrics.h"
#include "time_to_event_target.h"
#include "training_batcher_setup.h"
#include "training_executor.h"
#include "training_input_graph.h"
#include "cyxwiz/model_evaluation.h"
#include "cyxwiz/portable_random.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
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
    if (m.time_to_event_mode) {
        s.c_index = m.test_measure.value;
        s.c_index_text = m.test_measure.text;
        s.strata = m.test_c_index_strata;
        s.events = static_cast<int64_t>(m.test_events);
    }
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

// The settings every cross-validation checks first; "" when they hold.
std::string FoldSettingsRefusal(const CrossValidationSettings& settings) {
    if (settings.folds < 2 || settings.folds > 20) return "folds must be 2 to 20";
    if (settings.repeats < 1 || settings.repeats > kMaxCrossValidationRepeats)
        return "repeats must be 1 to " + std::to_string(kMaxCrossValidationRepeats);
    if (!settings.fold_of_row.empty() && settings.repeats > 1)
        return "a fold column gives one set of folds, and each repeat draws new folds: set Repeats to 1, or leave the "
               "fold column out to draw the folds";
    return "";
}

// A Data Split whose parts are made of whole classes: the folds are drawn
// from the rows, so every class would be in every fold. `otherwise`: what
// else the user can do, after the first way out.
std::string WholeClassesFoldsRefusal(const char* otherwise) {
    return std::string("this Data Split keeps whole classes apart, and cross-validation draws its folds from the rows, so "
                       "every class would be in every fold: set the Data Split's Parts are made of to Rows") +
           otherwise;
}

// A split that keeps the rows of one value together: the folds are drawn from
// the rows, so a fold would be scored on people it learned.
std::string GroupFoldsRefusal(const std::string& column, const char* otherwise) {
    return "the split keeps the rows of one '" + column + "' together, and cross-validation draws its folds from the rows, so one '" + column +
           "' would be in several folds: clear the Data Split's Keep together, and set the column's use on the Data Input to Not used if it is "
           "Group" + otherwise;
}

// The graph's split with the fold block of `plan`: a separate Test input
// stays out of every fold (owner D10); the folds keep the shares of
// `stratify_column` ("" none), their validation parts those of
// `validation_column`. The fold and repeat are set per run.
TrainingSplitPolicy FoldBlockPolicy(TrainingSplitPolicy policy, const FoldPlanSettings& plan,
                                    const std::string& stratify_column, const std::string& validation_column) {
    policy.test_input = -1;
    policy.validation_input = -1;
    policy.validation_label_column.clear();
    policy.test_label_column.clear();
    TrainingSplitFold fold;
    fold.folds = plan.folds;
    fold.seed = plan.seed;
    fold.stratify_column = stratify_column;
    fold.validation_stratify_column = validation_column;
    fold.validation_share = plan.validation_share;
    fold.given_folds = plan.given_folds;
    fold.given_validation = plan.given_validation;
    policy.fold = std::move(fold);
    return policy;
}

// The graph's own split (the rows the pipeline run marks), else the one
// training applies to the table (no Data Split, or one that neither shuffles
// nor stratifies).
TrainingSplitPolicy GraphSplitPolicy(const TrainingConfiguration& config, const CrossValidationGraph& graph,
                                     const std::string& label_column) {
    if (const auto own = TrainingSplitPolicyOf(graph.nodes, graph.links)) return *own;
    TrainingSplitPolicy policy;
    policy.label_column = label_column;
    policy.train = config.train_ratio;
    policy.val = config.val_ratio;
    policy.test = config.test_ratio;
    policy.seed = static_cast<uint32_t>(std::max(0, config.split_seed));
    policy.stratified = config.stratified;
    policy.shuffle = config.dataset_roles.policy.shuffle;
    policy.continuous_target = UsesContinuousTargetMetrics(config);
    if (UsesTimeToEventTargets(config)) policy.stratify_column = config.target.event_column;
    return policy;
}

// The rows of a registered table in memory; 0 when it is not (unknown).
int64_t RowsInMemory(const std::string& dataset_name) {
    if (dataset_name.empty()) return 0;
    const auto dataset = DataRegistry::Instance().GetArrowDataset(dataset_name);
    return dataset && dataset->GetArrowTable() ? dataset->GetArrowTable()->num_rows() : 0;
}

// "Adam 0.005": the optimizer and its learning rate, as the card says them.
std::string OptimizerText(const TrainingConfiguration& config) {
    char rate[32];
    std::snprintf(rate, sizeof(rate), "%g", static_cast<double>(config.learning_rate));
    return config.GetOptimizerName() + " " + rate;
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
// with `error` when the steps cannot run per fold. `stratify_column`: the
// column whose shares the folds keep ("" none); `validation_column`: the one
// the validation part keeps (time to event: always the event).
bool FoldStepsOf(const TrainingConfiguration& config, const CrossValidationGraph* graph, const std::string& label_column,
                 const std::string& stratify_column, const std::string& validation_column, const FoldPlanSettings& plan,
                 FoldSteps& steps, std::string& error) {
    if (!graph || config.is_time_series) return true;
    const int feeder = TrainingInputFeeder(graph->nodes, graph->links);
    const gui::MLNode* fed = training_input::FindNode(graph->nodes, feeder);
    if (!fed || training_input::IsSource(*fed)) return true;
    const gui::MLNode* source = nullptr;
    if (!OneTrainingSource(graph->nodes, graph->links, feeder, source, error)) return false;
    if (!ComputePreparedDataKey(graph->nodes, graph->links, feeder, DataRegistry::Instance(), graph->roots.project).table_path)
        return true;
    TrainingSplitPolicy policy = GraphSplitPolicy(config, *graph, label_column);
    // The label as the graph's split names it (classes), or the event column.
    const auto as_named = [&](const std::string& column) {
        return !column.empty() && column == label_column ? policy.label_column : column;
    };
    const std::string fold_stratify = as_named(stratify_column), fold_validation = as_named(validation_column);
    steps.run = true;
    steps.feeder = feeder;
    steps.policy = FoldBlockPolicy(std::move(policy), plan, fold_stratify, fold_validation);
    return true;
}

// A fold run's table leaves the registry with the fold.
struct RegisteredUntilEnd {
    std::string name;
    ~RegisteredUntilEnd() {
        if (!name.empty()) DataRegistry::Instance().UnregisterTabularDataset(name);
    }
};

// The table of the steps before the Data Split, run again under `policy` (a
// fold's marks, or all rows'), their files under `scratch`. `whose` names
// the marks in the words ("the fold").
struct FoldStepsRun {
    std::shared_ptr<arrow::Table> table;
    std::vector<int8_t> marks;            // each row's: 0 training, 1 validation, 2 held out
    std::map<int, std::string> outcomes;  // the steps' outcome lines, by node id
    bool cancelled = false;
    std::string error;  // why there is no table ("" when there is)
};
FoldStepsRun RunPolicySteps(const CrossValidationGraph& graph, int feeder, const TrainingSplitPolicy& policy,
                            const std::string& whose, const std::filesystem::path& scratch,
                            const std::function<bool()>& should_cancel, RegisteredUntilEnd& made_here) {
    FoldStepsRun out;
    StepRunOverride run_override{policy, scratch};
    const PreparedStepResult prepared = PrepareStepResult(graph.nodes, graph.links, feeder, DataRegistry::Instance(),
                                                          graph.roots, MaterializationCacheConfig{}, should_cancel, {},
                                                          nullptr, &run_override);
    if (prepared.ran && prepared.ok) made_here.name = prepared.dataset;
    if (prepared.cancelled) {
        out.cancelled = true;
        out.error = "cancelled";
        return out;
    }
    if (!prepared.ok) {
        out.error = "the data steps before the Data Split failed: " + prepared.error;
        return out;
    }
    // A table the steps did not make again holds none of these marks.
    if (!prepared.ran) {
        out.error = "the data steps before the Data Split did not run again for " + whose +
                    ", so its rows are not marked for it";
        return out;
    }
    const auto made = DataRegistry::Instance().GetArrowDataset(prepared.dataset);
    if (!made || !made->GetArrowTable()) {
        out.error = "the data steps' table is kept on disk, and cross-validation reads it from memory. Raise the data "
                    "budget (Preferences) or use fewer rows.";
        return out;
    }
    out.table = made->GetArrowTable();
    out.marks = PartitionValues(out.table);
    if (out.marks.size() != static_cast<size_t>(out.table->num_rows())) {
        out.error = "the data steps' table has lost the marks of " + whose;
        return out;
    }
    out.outcomes = prepared.outcomes;
    return out;
}

// A fold's table: the steps run again with the marks of fold `fold` of
// repeat `repeat` (0-based).
FoldStepsRun RunFoldSteps(const CrossValidationGraph& graph, int feeder, const TrainingSplitPolicy& policy, int repeat,
                          int fold, const std::filesystem::path& scratch, const std::function<bool()>& should_cancel,
                          RegisteredUntilEnd& made_here) {
    TrainingSplitPolicy fold_policy = policy;
    fold_policy.fold->repeat = repeat;
    fold_policy.fold->fold = fold;
    return RunPolicySteps(graph, feeder, fold_policy, "the fold", scratch, should_cancel, made_here);
}

}  // namespace

bool OneTrainingSource(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int feeder,
                       const gui::MLNode*& source, std::string& error) {
    source = nullptr;
    const auto ancestors = CollectAncestorNodeIds(feeder, links);
    for (const auto& node : nodes) {
        if (!training_input::IsSource(node) || !ancestors.count(node.id)) continue;
        if (source) {
            error = "cross-validation runs the data steps before the Data Split again for each fold, from the training "
                    "input's rows, and these steps read more than one Data Input: join the tables into one input first";
            return false;
        }
        source = &node;
    }
    return true;
}

CrossValidationTarget CrossValidationTargetOf(const TrainingConfiguration& config) {
    if (UsesTimeToEventTargets(config)) return CrossValidationTarget::TimeToEvent;
    return UsesContinuousTargetMetrics(config) ? CrossValidationTarget::Numbers : CrossValidationTarget::Classes;
}

bool UsesValidationPart(ValidationPart part, CrossValidationTarget target) {
    switch (part) {
        case ValidationPart::On: return true;
        case ValidationPart::Off: return false;
        case ValidationPart::ByTarget: return target == CrossValidationTarget::TimeToEvent;
    }
    return false;
}

std::string TooFewEventsReason(int folds, int64_t smallest_fold_events) {
    if (smallest_fold_events >= 2) return "";
    return "Too few events for " + std::to_string(folds) + " folds: the smallest fold would hold " +
           std::to_string(smallest_fold_events) + (smallest_fold_events == 1 ? " event" : " events");
}

std::string TooFewValidationEventsReason(int fold, int repeat, int repeats, int64_t events) {
    if (events >= 2) return "";
    return "Too few events in a validation part: fold " + std::to_string(fold) +
           (repeats > 1 ? " of repeat " + std::to_string(repeat) : std::string()) + "'s would hold " +
           std::to_string(events) + (events == 1 ? " event" : " events") +
           ", and its C-index picks the best epoch. Use fewer folds, give the Data Split a larger validation share, "
           "or turn the validation part off";
}

namespace {
CrossValidationOutcome RunFolds(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                                const std::string& label_column, int epochs, int batch_size,
                                const CrossValidationSettings& settings, const CrossValidationCallbacks& callbacks,
                                const CrossValidationGraph* graph, std::string& where);
}  // namespace

CrossValidationOutcome RunCrossValidation(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                                         const std::string& label_column, int epochs, int batch_size,
                                         const CrossValidationSettings& settings, const CrossValidationCallbacks& callbacks,
                                         const CrossValidationGraph* graph) {
    // Whatever goes wrong inside (a fold's scoring, a step, a callback) ends
    // the run with its words and the fold it was in, so the view that
    // started it always hears how it ended and never stays "running".
    std::string where;
    const auto failed = [&](const std::string& what) {
        CrossValidationOutcome out;
        out.target = label_column;
        out.folds = settings.folds;
        out.repeats = settings.repeats;
        out.error = where.empty() ? what : where + ": " + what;
        return out;
    };
    try {
        return RunFolds(config, dataset, label_column, epochs, batch_size, settings, callbacks, graph, where);
    } catch (const std::exception& e) {
        return failed(e.what());
    } catch (...) {
        return failed("an unexpected error stopped the run");
    }
}

namespace {
CrossValidationOutcome RunFolds(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                                const std::string& label_column, int epochs, int batch_size,
                                const CrossValidationSettings& settings, const CrossValidationCallbacks& callbacks,
                                const CrossValidationGraph* graph, std::string& where) {
    const auto start = std::chrono::steady_clock::now();
    CrossValidationOutcome result;
    result.target = label_column;
    result.folds = settings.folds;
    result.repeats = settings.repeats;
    result.try_note = TryRunNote(config.loader);
    const auto fail = [&result](std::string why) {
        result.error = std::move(why);
        result.ok = false;
        return result;
    };
    // A set with named parts (paired speech, TOFIX251 251.13; the noisy and the
    // clean sound of a noise removal graph, 251.21d) has no table to fold.
    if (config.loader_pins.OfTable())
        return fail("the Data Loader gives '" + config.dataset_name + "' by pins of its own, and cross-validation folds a "
                    "table's Data and Labels: train it with Train and its Data Split");
    if (config.HasFields())
        return fail("'" + config.dataset_name + "' is " +
                    (UsesSoundTargets(config) ? "sound the graph learns to take noise out of"
                                              : "data of several parts") +
                    ", and cross-validation folds the rows of a prepared table: train it with Train and its Data Split");
    if (config.target.origin == TargetOrigin::Input)
        return fail("the model learns the rows it reads, and cross-validation scores each fold by a column to predict: "
                    "train it with Train and its Data Split");
    if (!dataset || !dataset->GetArrowTable()) return fail("the prepared table is not in memory");
    if (config.sequence_batch.enabled)
        return fail("cross-validation trains tables of rows; token and sequence graphs are not supported yet");
    if (config.dataset_roles.policy.whole_classes) return fail(WholeClassesFoldsRefusal(", or train the graph once"));
    if (const std::string& group = config.dataset_roles.policy.group_column; !group.empty()) return fail(GroupFoldsRefusal(group, ", or train the graph once"));
    if (const std::string refusal = FoldSettingsRefusal(settings); !refusal.empty()) return fail(refusal);
    for (const double share : settings.train_shares)
        if (!(share > 0.0 && share <= 1.0)) return fail("each share of the training rows must be above 0 and at most 1");
    const bool curve = !settings.train_shares.empty();
    if (!settings.validation_rows_of_fold.empty() && settings.fold_of_row.empty())
        return fail("given validation parts need given folds");
    epochs = std::max(1, epochs);
    batch_size = std::max(1, batch_size);
    result.graph_epochs = epochs;
    result.batch_size = batch_size;
    result.optimizer = OptimizerText(config);
    result.time_series = config.is_time_series;
    // A separate Test input no data step joined to the table: the left-out
    // count below holds none of its rows, though Test scores them.
    if (config.dataset_roles.test.IsSupplied() && !config.dataset_roles.test.joined_to_training) {
        result.test_input = true;
        result.test_input_rows = RowsInMemory(config.dataset_roles.test.dataset_name);
    }
    result.kind = CrossValidationTargetOf(config);
    const bool time_to_event = result.kind == CrossValidationTarget::TimeToEvent;
    // The learning curve's views follow accuracy or MAE per share (follow-up:
    // per-share C-index).
    if (time_to_event && curve)
        return fail("the learning curve scores accuracy or MAE at each share; a time-to-event graph (Cox Loss) is "
                    "scored by its C-index, which the learning curve does not report yet. Use Cross-validation, "
                    "which scores each fold by its C-index");
    // Each fold carves its own parts from the training rows (owner D10).
    if (config.dataset_roles.dev.IsSupplied())
        return fail("cross-validation carves each fold's rows from the training rows, and this Data Split takes a "
                    "separate Validation input: remove that input to cross-validate the graph (a separate Test input "
                    "may stay; it is left out of the folds)");
    // The validation part (owner D6): the Data Split's validation share of
    // its training and validation rows. A learning curve keeps every fold's
    // training rows for its shares.
    result.validation_part = !curve && UsesValidationPart(settings.validation_part, result.kind);
    if (result.validation_part) {
        const double parts = static_cast<double>(config.train_ratio) + static_cast<double>(config.val_ratio);
        result.validation_share = parts > 0.0 ? static_cast<double>(config.val_ratio) / parts : 0.0;
        if (!(result.validation_share > 0.0 && result.validation_share < 1.0))
            return fail("the validation part takes the Data Split's validation share of each fold's training rows, and "
                        "the graph's validation share is 0: give the Data Split a validation share, or turn the "
                        "validation part off");
    }

    std::shared_ptr<arrow::Table> table = dataset->GetArrowTable();
    if (!table->GetColumnByName(label_column)) return fail("the target column '" + label_column + "' is not in the prepared table");
    // Time to event: the event column, and the strata column the C-index is
    // scored inside (the Cox Loss's unless the settings name one).
    const std::string event_column = time_to_event ? config.target.event_column : std::string();
    if (time_to_event) {
        if (event_column.empty() || !table->GetColumnByName(event_column))
            return fail("the event column '" + event_column + "' is not in the prepared table");
        result.strata_column = settings.strata_column.value_or(ConcordanceStrataColumn(config.loss_params));
        // Named before anything trains, with where it was set (a graph saved
        // before By strata kept "(none)" as its strata column).
        if (!result.strata_column.empty() && !table->GetColumnByName(result.strata_column))
            return fail(settings.strata_column
                            ? "the Cross-Validation strata column '" + result.strata_column +
                                  "' is not a column of the prepared table: pick one of its columns, or turn By strata off"
                            : "the Cox Loss's strata column '" + result.strata_column +
                                  "' is not a column of the prepared table: pick one of its columns in the Cox Loss, or "
                                  "turn the Cross-Validation's By strata off");
    }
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

    // The fold plan: given folds, folds that keep each class's share (time
    // to event: the event's share), or shuffled ones.
    const std::string stratify_column = !settings.stratified ? std::string()
                                        : time_to_event       ? event_column
                                        : result.kind == CrossValidationTarget::Classes ? label_column
                                                                                        : std::string();
    // The validation part keeps the folds' shares; a time-to-event one keeps
    // the event share even when the folds do not (its C-index picks the best
    // epoch, and needs events).
    const std::string validation_column = time_to_event ? event_column : stratify_column;
    FoldPlanSettings plan;
    plan.folds = settings.folds;
    plan.repeats = settings.repeats;
    plan.seed = settings.seed;
    plan.validation_share = result.validation_part ? result.validation_share : 0.0;
    plan.given_folds = settings.fold_of_row;
    plan.given_validation = settings.validation_rows_of_fold;
    FoldSteps steps;
    if (!FoldStepsOf(config, graph, label_column, stratify_column, validation_column, plan, steps, error)) return fail(error);

    // Each repeat's folds of the table in memory: the folds a run without
    // steps to run again trains, and (time to event) the events each fold
    // would hold, checked before anything trains.
    std::vector<int> strata;
    if (!stratify_column.empty()) {
        auto read = StrataOfColumn(table, stratify_column);
        if (!read.ok()) return fail("the classes of '" + stratify_column + "' cannot be read: " + read.status().ToString());
        strata = std::move(*read);
    }
    std::vector<int> validation_strata = strata;
    if (validation_column != stratify_column) {
        auto read = StrataOfColumn(table, validation_column);
        if (!read.ok()) return fail("the classes of '" + validation_column + "' cannot be read: " + read.status().ToString());
        validation_strata = std::move(*read);
    }
    std::vector<char> events;
    if (time_to_event) {
        auto read = EventsOfColumn(table, event_column);
        if (!read.ok()) return fail(read.status().message());
        events = std::move(*read);
        for (size_t row = 0; row < n; ++row)
            if (!is_test[row] && events[row]) ++result.events;
    }
    std::vector<std::vector<int>> fold_plans;
    for (int r = 0; r < settings.repeats; ++r) {
        fold_plans.push_back(FoldOfRows(is_test, strata, plan, r, error));
        if (fold_plans.back().empty()) return fail(error);
        if (time_to_event) {
            std::vector<int64_t> fold_events(static_cast<size_t>(settings.folds), 0);
            for (size_t row = 0; row < n; ++row)
                if (fold_plans.back()[row] >= 0 && events[row]) ++fold_events[static_cast<size_t>(fold_plans.back()[row])];
            const std::string too_few =
                TooFewEventsReason(settings.folds, *std::min_element(fold_events.begin(), fold_events.end()));
            if (!too_few.empty()) return fail(too_few);
            // And each fold's validation part, before anything trains. Not
            // when the data steps run again per fold: their rows come from
            // the training input, not this prepared table, and can differ (a
            // step that drops rows), so each fold's own check decides.
            for (int k = 0; result.validation_part && !steps.run && k < settings.folds; ++k) {
                const auto marks = FoldMarks(fold_plans.back(), validation_strata, plan, r, k);
                int64_t validation_events = 0;
                for (size_t row = 0; row < n; ++row)
                    if (marks[row] == kFoldValidation && events[row]) ++validation_events;
                const std::string reason = TooFewValidationEventsReason(k + 1, r + 1, settings.repeats, validation_events);
                if (!reason.empty()) return fail(reason);
            }
        }
    }

    const std::vector<double> shares = curve ? settings.train_shares : std::vector<double>{1.0};
    const int runs = static_cast<int>(shares.size()) * settings.repeats * settings.folds;

    // Checkpoints of the folds go to a scratch folder that is removed after.
    const std::filesystem::path scratch = NewFoldsScratch("");
    const RemoveAfter remove_after{scratch};

    int run_number = 0;
    for (const double share : shares) {
        for (int r = 0; r < settings.repeats; ++r) {
            for (int k = 0; k < settings.folds; ++k) {
                ++run_number;
                const std::string which = "fold " + std::to_string(k + 1) +
                                          (settings.repeats > 1 ? " (repeat " + std::to_string(r + 1) + ")" : std::string());
                where = which;  // named by a failure thrown inside the fold
                const auto run_start = std::chrono::steady_clock::now();
                CrossValidationProgress progress;
                progress.run = run_number;
                progress.runs = runs;
                progress.fold = k + 1;
                progress.folds = settings.folds;
                progress.repeat = r + 1;
                progress.repeats = settings.repeats;
                progress.share = share;
                progress.epochs = epochs;
                progress.kind = result.kind;
                progress.validation_part = result.validation_part;
                progress.may_stop_early = result.validation_part && config.early_stopping_patience > 0;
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
                // So do its checkpoints (declared before the run that writes
                // them, so they go after it): a run of many folds never keeps
                // more than one fold's on disk.
                const std::filesystem::path checkpoints = scratch / ("run_" + std::to_string(run_number));
                RemoveAfter fold_checkpoints{checkpoints};
                RegisteredUntilEnd made_here;
                if (steps.run) {
                    fold_step_files.path = scratch / ("steps_" + std::to_string(run_number));
                    FoldStepsRun ran = RunFoldSteps(*graph, steps.feeder, steps.policy, r, k, fold_step_files.path,
                                                    callbacks.should_cancel, made_here);
                    if (ran.cancelled) {
                        result.cancelled = true;
                        return fail("cancelled");
                    }
                    if (!ran.error.empty()) return fail(which + ": " + ran.error);
                    fold_table = ran.table;
                    marks = std::move(ran.marks);
                    if (!fold_table->GetColumnByName(label_column))
                        return fail(which + ": the target column '" + label_column + "' is not in the data steps' table");
                    // Its classes numbered as the whole table's, so every fold
                    // names them alike.
                    if (classes) {
                        auto numbered = WithClassColumn(fold_table, *classes);
                        if (!numbered.ok())
                            return fail(which + ": cannot number the classes of '" + label_column + "': " +
                                        numbered.status().ToString());
                        fold_table = *numbered;
                    }
                } else {
                    marks = FoldMarks(fold_plans[static_cast<size_t>(r)], validation_strata, plan, r, k);
                }
                // The validation part's events as the fold's run marks them (the
                // steps' table included), before it trains.
                if (time_to_event && result.validation_part) {
                    std::vector<char> steps_events;
                    if (steps.run) {
                        auto read = EventsOfColumn(fold_table, event_column);
                        if (!read.ok()) return fail(which + ": " + read.status().message());
                        steps_events = std::move(*read);
                    }
                    const std::vector<char>& fold_events = steps.run ? steps_events : events;
                    int64_t validation_events = 0;
                    for (size_t row = 0; row < marks.size() && row < fold_events.size(); ++row)
                        if (marks[row] == kFoldValidation && fold_events[row]) ++validation_events;
                    const std::string reason = TooFewValidationEventsReason(k + 1, r + 1, settings.repeats, validation_events);
                    if (!reason.empty()) return fail(reason);
                }
                for (size_t row = 0; row < marks.size(); ++row) {
                    if (marks[row] == kFoldHeldOut) held_out.push_back(static_cast<int64_t>(row));
                    else if (marks[row] == kFoldTrain || marks[row] == kFoldValidation) training.push_back(static_cast<int64_t>(row));
                }
                if (training.empty() || held_out.empty())
                    return fail(which + " has no rows to " + (training.empty() ? "train on" : "score"));
                if (share < 1.0) {
                    std::mt19937 rng(settings.seed + static_cast<uint32_t>(k) * 1009u + static_cast<uint32_t>(r) * 7919u +
                                     static_cast<uint32_t>(std::lround(share * 1000.0)));
                    cyxwiz::portable::Shuffle(training.begin(), training.end(), rng);
                    training.resize(std::max<size_t>(1, static_cast<size_t>(std::lround(share * static_cast<double>(training.size())))));
                }
                std::sort(training.begin(), training.end());
                // The training rows keep their marks, so the Train batcher reads
                // every row marked 0 and the validation batcher every row marked 1
                // (whatever the steps marked before); the held-out rows are
                // scored whole, without marks.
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
                // as its one table. With a validation part it trains as the graph
                // does (its early stopping), keeps the best epoch and is scored
                // with it; without one, for its epochs, scored at the last one
                // (early stopping and the best-epoch restore would pick the epoch
                // by the fold being scored).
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
                fold.early_stopping_patience = result.validation_part ? config.early_stopping_patience : 0;
                fold.save_best_checkpoint = result.validation_part;
                fold.checkpoint_dir = checkpoints.string();
                fold.epochs = epochs;
                fold.dataset_name = kTrainName;
                // The C-index (validation part and held-out rows) inside the
                // settings' strata; the loss itself does not read them.
                if (time_to_event) {
                    fold.loss_params["strata_column"] = result.strata_column;
                    for (auto& loss : fold.losses)
                        if (loss.type == gui::NodeType::CoxLoss) loss.params["strata_column"] = result.strata_column;
                }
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
                if (!made) return fail(which + ": " + made_error);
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
                    progress.waiting.clear();
                    if (time_to_event && result.validation_part)
                        progress.val_c_index = executor.GetLiveMetrics().val_measure.value;
                    if (callbacks.on_progress) callbacks.on_progress(progress);
                };
                try {
                    executor.Train(epochs, batch_size, on_batch, on_epoch);
                } catch (const std::exception& e) {
                    return fail(which + ": training failed: " + e.what());
                }
                if (cancelled) {
                    result.cancelled = true;
                    return fail("cancelled");
                }
                const TrainingMetrics trained = executor.GetMetrics();
                if (trained.terminal_status == "failed")
                    return fail(which + ": " + (trained.terminal_reason.empty() ? std::string("training failed") : trained.terminal_reason));
                CrossValidationRun run;
                run.fold = k + 1;
                run.repeat = r + 1;
                run.share = share;
                for (const int8_t mark : training_marks) (mark == kFoldValidation ? run.fit_val_rows : run.train_rows) += 1;
                run.val_rows = static_cast<int64_t>(held_out.size());
                run.epochs = trained.current_epoch > 0 ? trained.current_epoch : epochs;
                if (result.validation_part) {
                    // Scored with the best epoch's weights, which the run put back.
                    // No C-index in any epoch is the validation part's; a best
                    // epoch whose weights did not come back is the checkpoint's.
                    if (trained.restored_checkpoint_epoch <= 0)
                        return fail(time_to_event && !trained.best_val_measure
                                        ? which + ": its validation part gave no C-index in any epoch (no pair of rows to "
                                                  "compare), so no epoch could be picked: use fewer folds, or turn the "
                                                  "validation part off"
                                        : which + ": the best epoch's weights could not be saved or put back, so the fold "
                                                  "cannot be scored with them (see the log)");
                    run.best_epoch = trained.restored_checkpoint_epoch;
                    if (time_to_event && trained.best_val_measure) run.best_val_c_index = *trained.best_val_measure;
                    if (!time_to_event) run.best_val_loss = trained.restored_checkpoint_val_loss;
                }
                std::shared_ptr<IExecutableModel> model = executor.ReleaseModel();
                if (!model) return fail(which + ": training gave no model");
                // The fold is scored with the run it trained in: its classes and
                // the loss's class weights worked out from this fold's Train rows
                // (class_weight=balanced), which the graph's configuration does
                // not hold (TOFIX242 2.4e).
                const TrainedRun trained_run{executor.GetConfig(), executor.GetLabelPolicy()};
                // Scored with the Normalize values this fold's run measured on
                // its Train rows (statistics training), as Run Test takes the
                // trained model's: the graph's configuration has none, and the
                // tester would refuse it as a changed graph.
                TrainingConfiguration scoring = fold;
                if (const std::string refusal =
                        TakeTrainedNormalization(trained_run.config.preprocessing, scoring.preprocessing);
                    !refusal.empty())
                    return fail(which + ": " + refusal);

                int64_t scored_rows = 0;
                const auto score = [&](const std::shared_ptr<ArrowDataset>& rows, CrossValidationScores& out) {
                    TestExecutor tester(scoring, rows, label_column, TestDatasetScope::EntireProvidedDataset);
                    tester.SetModel(model);
                    tester.SetTrainedRun(trained_run);
                    tester.Test(batch_size);
                    const TestingMetrics m = tester.GetMetrics();
                    if (!m.is_complete) {
                        error = which + ": scoring failed: " + m.status_message;
                        return false;
                    }
                    out = ScoresFrom(m);
                    scored_rows = m.total_samples;
                    if (time_to_event && !out.c_index) {
                        error = which + ": its held-out rows have no pair of rows to compare, so their C-index is not "
                                        "defined: use fewer folds";
                        return false;
                    }
                    return true;
                };
                if (!score(val_data, run.val)) return fail(error);
                if (callbacks.on_fold_data) {
                    CrossValidationFoldData data;
                    data.fold = run.fold;
                    data.repeat = run.repeat;
                    data.share = share;
                    data.train = train_table;
                    data.held_out = held_table;
                    data.trained_rows = static_cast<int64_t>(trained.train_sample_count);
                    data.scored_rows = scored_rows;
                    data.validated_rows = static_cast<int64_t>(trained.val_sample_count);
                    if (time_to_event)
                        data.val_c_index_history.assign(trained.val_measure_history.begin(), trained.val_measure_history.end());
                    data.restored_epoch = trained.restored_checkpoint_epoch;
                    callbacks.on_fold_data(data);
                }
                if (curve && !score(train_data, run.train)) return fail(error);
                run.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
                if (time_to_event)
                    spdlog::info("Cross-validation {} of {} (repeat {} of {}): {} training / {} validation / {} held-out rows, "
                                 "best epoch {}, C-index {}",
                                 which, settings.folds, run.repeat, settings.repeats, run.train_rows, run.fit_val_rows,
                                 run.val_rows, run.best_epoch, run.val.c_index_text);
                else
                    spdlog::info("Cross-validation {} of {} (share {:.2f}): {} training rows, {} validation rows, {} {:.4f}", which,
                                 settings.folds, share, run.train_rows, run.val_rows,
                                 result.kind == CrossValidationTarget::Numbers ? "MAE" : "accuracy",
                                 result.kind == CrossValidationTarget::Numbers ? run.val.mae : run.val.accuracy);
                if (callbacks.on_run) callbacks.on_run(run);
                result.runs.push_back(run);
                where.clear();
            }
        }
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.ok = true;
    return result;
}
}  // namespace

std::optional<FoldsReadGraph> FoldsGraphWithoutTestInput(const std::vector<gui::MLNode>& nodes,
                                                         const std::vector<gui::NodeLink>& links) {
    if (!FittedModelStepOf(nodes, links)) return std::nullopt;
    const auto split = TrainingSplitPolicyOf(nodes, links, /*in_order_too=*/true);
    if (!split || split->test_input < 0) return std::nullopt;
    const int apart = split->test_input;
    FoldsReadGraph read{nodes, links};
    std::erase_if(read.nodes, [apart](const gui::MLNode& node) { return node.id == apart; });
    std::erase_if(read.links,
                  [apart](const gui::NodeLink& link) { return link.from_node == apart || link.to_node == apart; });
    return read;
}

std::string FittedFoldSharesColumn(const arrow::Table& table, const FittedModelStep& step, const gui::MLNode& source) {
    // The model's own column when the table has it, else the Data Input's.
    const auto first_held = [&table](const std::string& model, const std::string& input) {
        for (const std::string* column : {&model, &input})
            if (!column->empty() && table.schema()->GetFieldIndex(*column) >= 0) return *column;
        return std::string();
    };
    switch (step.kind) {
        case CrossValidationTarget::TimeToEvent:
            return first_held(step.event_column, training_input::EventColumnOf(source, nullptr));
        case CrossValidationTarget::Classes: {
            const auto label = source.parameters.find("label_column");
            return first_held(step.target_column, label == source.parameters.end() ? std::string() : label->second);
        }
        case CrossValidationTarget::Numbers:
            break;
    }
    return {};
}

namespace {

// Why the graph's answer cannot be scored before anything runs: the rule's own
// refusal, or a column a model step does not name, said as what to do.
std::string FittedStepRefusal(const FittedModelStep& step) {
    if (!step.refusal.empty()) return step.refusal;
    for (const auto& member : step.members) {
        const auto unset = [&member](const std::string& column, const std::string& field) {
            return "'" + member.name + "' names no " + column + " column: choose the " + field + " column in the " +
                   member.model;
        };
        const bool time_to_event = member.kind == CrossValidationTarget::TimeToEvent;
        if (member.target_column.empty())
            return time_to_event ? unset("time", "Time") : unset("target", "Target");
        if (time_to_event && member.event_column.empty()) return unset("event", "Event");
    }
    return "";
}

// The first score of a kind, as the texts name it.
const char* ScoreName(CrossValidationTarget kind) {
    return kind == CrossValidationTarget::TimeToEvent ? "C-index"
           : kind == CrossValidationTarget::Numbers   ? "MAE"
                                                      : "accuracy";
}

// A strata column asked for with a model that gives no C-index.
std::string StrataRefusal(const FittedModelStep& step, const std::string& strata_column) {
    if (strata_column.empty() || step.kind == CrossValidationTarget::TimeToEvent) return "";
    return "the strata column '" + strata_column + "' is for the C-index of a time-to-event model, and this graph is "
           "scored by its " + ScoreName(step.kind) + ": turn By strata off";
}

// A column the scoring reads that the steps' table lacks, or holds more than
// once (two steps that wrote one name): the answer's, then the target's (its
// time and event).
std::string MissingColumnRefusal(const arrow::Table& table, const FittedModelStep& step) {
    const FittedModelWords words = step.Words();
    const std::string model = "the " + words.fitted + (words.several ? "' " : "'s ");
    const bool time_to_event = step.kind == CrossValidationTarget::TimeToEvent;
    std::vector<std::pair<std::string, std::string>> read;  // whose column, and its name
    read.emplace_back(step.IsBlend() ? "the Combine Predictions node's combined"
                                     : model + (time_to_event ? "risk" : "prediction"),
                      step.risk_column);
    if (time_to_event) {
        read.emplace_back(model + "time", step.time_column);
        read.emplace_back(model + "event", step.event_column);
    } else {
        read.emplace_back(model + "target", step.target_column);
    }
    for (const auto& [whose, column] : read) {
        const size_t found = table.schema()->GetAllFieldIndices(column).size();
        if (found == 0) return whose + " column '" + column + "' is not in the data steps' table";
        if (found > 1)
            return whose + " column '" + column + "' is in the data steps' table " + std::to_string(found) +
                   " times: give each step's column a name of its own";
    }
    return "";
}

// The one scoring of a fitted model's answer (a fold's held-out rows, the test
// rows of a fit on all rows): `rows` of the steps' table, by the answer's
// kind. Every row is scored: one the score cannot read (no label, number,
// time, event or answer: the model steps check their training rows only) is
// refused with the count, `whose` naming the rows ("its 60 held-out rows").
// Time to event: the C-index, inside each group of `strata_column` when set;
// none (and no error) when the rows have no pair to compare. False with
// `error` when there is no score.
bool ScoreFittedRows(const arrow::Table& table, const std::vector<int64_t>& rows, const FittedModelStep& step,
                     const std::string& strata_column, const std::string& whose, CrossValidationScores& scores,
                     std::string& error) {
    const auto refuse = [&](int64_t count, const std::string& lacks, const char* answer) {
        error = std::to_string(count) + " of " + whose + " have " + lacks + ", or no " +
                (step.IsBlend() ? "combined value (a feature, a blended column or a group with no value)"
                                : std::string(answer) + " (a feature with no value)") +
                ": fill or drop them before the " + step.Words().fitted;
        return false;
    };
    const auto numbers = [&](const std::string& column) {
        std::vector<double> values(rows.size(), NAN);
        ColumnNumbersAt(*table.GetColumnByName(column), 0, rows, values);
        return values;
    };
    switch (step.kind) {
        case CrossValidationTarget::TimeToEvent: {
            const std::vector<double> times = numbers(step.time_column), events = numbers(step.event_column),
                                      risks = numbers(step.risk_column);
            std::vector<std::string> strata;
            if (!strata_column.empty()) {
                strata.assign(rows.size(), std::string());
                ColumnTextAt(*table.GetColumnByName(strata_column), 0, rows, strata);
            }
            int64_t unreadable = 0;
            for (size_t i = 0; i < rows.size(); ++i)
                if (!(times[i] > 0.0) || !std::isfinite(times[i]) || (events[i] != 0.0 && events[i] != 1.0) ||
                    !std::isfinite(risks[i]))
                    ++unreadable;
            if (unreadable > 0) return refuse(unreadable, "no time above 0, no event of 0 or 1", "risk");
            const ConcordanceResult c = ConcordanceIndex(times, events, risks, strata);
            scores.c_index = c.index;
            scores.c_index_text = DescribeConcordance(c);
            scores.strata = c.strata;
            scores.events = static_cast<int64_t>(c.events);
            return true;
        }
        case CrossValidationTarget::Classes: {
            // Test's own count, over the classes of every row of the table.
            PredictionColumns columns;
            columns.truth = step.target_column;
            columns.predicted = step.risk_column;
            columns.rows = rows;
            TestingMetrics metrics;
            int64_t left_out = 0;
            const bool read = MetricsFromColumns(table, columns, metrics, left_out, error);
            if (left_out > 0) return refuse(left_out, "no label in '" + step.target_column + "'", "predicted class");
            if (!read) return false;
            scores = ScoresFrom(metrics);
            return true;
        }
        case CrossValidationTarget::Numbers: {
            const std::vector<double> truth = numbers(step.target_column), predicted = numbers(step.risk_column);
            int64_t unreadable = 0;
            for (size_t i = 0; i < rows.size(); ++i)
                if (!std::isfinite(truth[i]) || !std::isfinite(predicted[i])) ++unreadable;
            if (unreadable > 0) return refuse(unreadable, "no number in '" + step.target_column + "'", "predicted number");
            const RegressionMetrics m = ModelEvaluation::ComputeRegressionMetrics(truth, predicted);
            if (!m.success) {
                error = m.error_message;
                return false;
            }
            scores.mae = m.mae;
            scores.rmse = m.rmse;
            // As Test says it: numbers that do not vary have no R-squared.
            const bool vary = std::any_of(truth.begin(), truth.end(), [&truth](double v) { return v != truth.front(); });
            scores.r2 = vary ? m.r_squared : NAN;
            return true;
        }
    }
    return false;
}

// What the fits said of their rows: the columns each Cox Model behind the
// answer left out, for a blend under its step's name.
std::string FitNote(const FittedModelStep& step, const std::map<int, std::string>& outcomes) {
    std::string note;
    for (const auto& member : step.members) {
        const auto outcome = outcomes.find(member.node);
        const std::string part = outcome == outcomes.end() ? std::string() : CoxLeftOutPart(outcome->second);
        if (part.empty()) continue;
        if (!note.empty()) note += "; ";
        if (step.IsBlend()) note += "'" + member.name + "': ";
        note += part;
    }
    return note;
}

// For the log: "C-index 0.643", "accuracy 0.9333, macro F1 0.9331", "MAE 1.2,
// RMSE 1.6, R-squared 0.81"; "C-index -" without scores.
std::string ScoresText(CrossValidationTarget kind, const CrossValidationScores* scores) {
    if (!scores) return std::string(ScoreName(kind)) + " -";
    if (kind == CrossValidationTarget::TimeToEvent) return "C-index " + scores->c_index_text;
    char text[128];
    if (kind == CrossValidationTarget::Classes) {
        std::snprintf(text, sizeof(text), "accuracy %.4f, macro F1 %.4f", scores->accuracy, scores->macro_f1);
        return text;
    }
    std::snprintf(text, sizeof(text), "MAE %.6g, RMSE %.6g, R-squared ", scores->mae, scores->rmse);
    std::string line = text;
    if (!std::isfinite(scores->r2)) return line + "not defined";
    std::snprintf(text, sizeof(text), "%.4f", scores->r2);
    return line + text;
}

// What was fitted, for the log: the step, or a blend's model steps.
std::string FittedInLog(const FittedModelStep& step) {
    return (step.IsBlend() ? "the model steps of '" : "'") + step.name + "'";
}

// The fitted-model cross-validation (see RunFittedModelCrossValidation).
CrossValidationOutcome RunFittedFolds(const CrossValidationGraph& graph, const CrossValidationSettings& settings,
                                      const CrossValidationCallbacks& callbacks, std::string& where) {
    const auto start = std::chrono::steady_clock::now();
    CrossValidationOutcome result;
    result.kind = CrossValidationTarget::TimeToEvent;
    result.fitted = true;
    result.folds = settings.folds;
    result.repeats = settings.repeats;
    const auto fail = [&result](std::string why) {
        result.error = std::move(why);
        result.ok = false;
        return result;
    };
    const auto step = FittedModelStepOf(graph.nodes, graph.links);
    if (!step)
        return fail(std::string("cross-validation without training needs a graph whose Data Split's training rows come "
                                "through a model step it can fit (") +
                    kFittedModelNames +
                    ") and that has no loss; a graph with a loss trains each fold (Train's own checks)");
    const bool time_to_event = step->kind == CrossValidationTarget::TimeToEvent;
    const FittedModelWords words = step->Words();
    result.kind = step->kind;
    result.words = words;
    if (const std::string refusal = FittedStepRefusal(*step); !refusal.empty()) return fail(refusal);
    result.target = time_to_event ? step->time_column : step->target_column;
    if (const std::string refusal = FoldSettingsRefusal(settings); !refusal.empty()) return fail(refusal);
    const std::string this_model = "this graph's " + words.fitted + " ";
    if (!settings.train_shares.empty())
        return fail("the learning curve trains each fold on shares of its training rows and scores accuracy or MAE; " +
                    this_model + words.Is() + " fitted, not trained, and " +
                    (step->IsBlend() ? "'" + words.blend + "' is " : std::string()) + "scored by its " +
                    ScoreName(step->kind) + ". Use Cross-validation, which scores each fold by its " +
                    ScoreName(step->kind));
    if (settings.validation_part == ValidationPart::On)
        return fail("a validation part picks the best epoch, and " + this_model + words.Is() +
                    " fitted in one go (no epochs): turn the validation part off");
    if (!settings.validation_rows_of_fold.empty())
        return fail("given validation parts need a validation part, and " + this_model + words.Has() +
                    " no epochs to pick");
    result.strata_column = settings.strata_column.value_or(std::string());
    if (const std::string refusal = StrataRefusal(*step, result.strata_column); !refusal.empty()) return fail(refusal);

    // The training input: one Data Input, its table in memory.
    const int feeder = TrainingInputFeeder(graph.nodes, graph.links);
    const gui::MLNode* source = nullptr;
    if (std::string error; !OneTrainingSource(graph.nodes, graph.links, feeder, source, error)) return fail(error);
    if (!source) return fail("no Data Input feeds the Data Split's training rows");
    const std::string dataset_name = training_input::DatasetName(*source);
    const auto dataset = dataset_name.empty() ? nullptr : DataRegistry::Instance().GetArrowDataset(dataset_name);
    if (!dataset || !dataset->GetArrowTable())
        return fail("'" + source->name + "' is not loaded in memory: load it (or raise the data budget in Preferences "
                    "when it is kept on disk), then run again");
    const std::shared_ptr<arrow::Table> table = dataset->GetArrowTable();
    const std::string& event_column = step->event_column;
    // The source's rows are marked for the folds, so only the column whose
    // shares they keep is read here (the event, with its counts, or the class
    // label); the others are read from each fold's table, which a step may
    // have made. An event column the steps make: the folds keep the shares of
    // the Data Input's own event column (as the pipeline run marks the split),
    // else none, and each fold counts its own events. A target the steps make:
    // the shares of the Data Input's own label column, else none.
    const bool events_at_source = time_to_event && table->GetColumnByName(event_column) != nullptr;
    const std::string shares_column = FittedFoldSharesColumn(*table, *step, *source);
    if (time_to_event) {
        if (!events_at_source && shares_column.empty())
            spdlog::warn("Cross-validation of '{}': the event column '{}' is made by the data steps, not in the Data "
                         "Input: the folds are not stratified, and each fold's events are counted after its steps",
                         source->name, event_column);
        else if (!events_at_source)
            spdlog::info("Cross-validation of '{}': the event column '{}' is made by the data steps: the folds keep the "
                         "shares of the Data Input's event column '{}', and each fold's events are counted after its "
                         "steps",
                         source->name, event_column, shares_column);
    } else if (step->kind == CrossValidationTarget::Classes && settings.stratified) {
        if (shares_column.empty())
            spdlog::warn("Cross-validation of '{}': the target column '{}' is made by the data steps, not in the Data "
                         "Input: the folds are not stratified",
                         source->name, step->target_column);
        else if (shares_column != step->target_column)
            spdlog::info("Cross-validation of '{}': the target column '{}' is made by the data steps: the folds keep the "
                         "shares of the Data Input's label column '{}'",
                         source->name, step->target_column, shares_column);
    }

    // The graph's split (a Data Split that keeps its rows' order too) with the
    // fold block; a supplied Test input stays out of every fold.
    auto own = TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
    if (!own) return fail("the Data Split's rows cannot be marked for the folds (a supplied input with several Data Inputs)");
    if (own->whole_classes) return fail(WholeClassesFoldsRefusal(""));
    if (!own->group_column.empty()) return fail(GroupFoldsRefusal(own->group_column, ""));
    if (own->validation_input >= 0)
        return fail("cross-validation carves each fold's rows from the training rows, and this Data Split takes a "
                    "separate Validation input: remove that input to cross-validate the graph (a separate Test input "
                    "may stay; it is left out of the folds)");
    // A separate Test input is left out of the folds and of their counts; a
    // fit on all rows scores it.
    if (own->test_input >= 0) {
        result.test_input = true;
        if (const gui::MLNode* input = training_input::FindNode(graph.nodes, own->test_input)) {
            const auto name = input->parameters.find("dataset_name");
            if (name != input->parameters.end()) result.test_input_rows = RowsInMemory(name->second);
        }
    }
    FoldPlanSettings fold_plan;
    fold_plan.folds = settings.folds;
    fold_plan.repeats = settings.repeats;
    fold_plan.seed = settings.seed;
    fold_plan.given_folds = settings.fold_of_row;
    const TrainingSplitPolicy policy =
        FoldBlockPolicy(*own, fold_plan, settings.stratified ? shares_column : std::string(), std::string());

    // Each repeat's folds of the source rows, before any fold runs: the rows
    // used, the graph's test rows left out and (an event column in the
    // source) the events each fold would hold (too few: refused, M7).
    const SplitPartitionOptions split = SplitOptionsOf(policy, *table, "Cross-validation of '" + source->name + "'");
    std::vector<char> events;
    if (events_at_source) {
        auto read = EventsOfColumn(table, event_column);
        if (!read.ok()) return fail(read.status().message());
        events = std::move(*read);
    }
    for (int r = 0; r < settings.repeats; ++r) {
        TrainingSplitFold repeat = *policy.fold;
        repeat.repeat = r;
        auto plan = FoldPlanOfTable(table, split, repeat, split.log_context);
        if (!plan.ok()) return fail(plan.status().message());
        std::vector<int64_t> fold_events(static_cast<size_t>(settings.folds), 0);
        int64_t used = 0, used_events = 0;
        for (size_t row = 0; row < plan->fold_of_row.size(); ++row) {
            const int k = plan->fold_of_row[row];
            if (k < 0) continue;
            ++used;
            if (events_at_source && events[row]) {
                ++used_events;
                ++fold_events[static_cast<size_t>(k)];
            }
        }
        if (r == 0) {
            result.rows = used;
            result.events = used_events;
            result.test_rows_left_out = table->num_rows() - used;
        }
        if (!events_at_source) continue;
        const std::string too_few = TooFewEventsReason(settings.folds, *std::min_element(fold_events.begin(), fold_events.end()));
        if (!too_few.empty()) return fail(too_few);
    }

    const std::filesystem::path scratch = NewFoldsScratch("fitted_");
    const RemoveAfter remove_after{scratch};

    const int runs = settings.repeats * settings.folds;
    int run_number = 0;
    for (int r = 0; r < settings.repeats; ++r) {
        for (int k = 0; k < settings.folds; ++k) {
            ++run_number;
            const std::string which = "fold " + std::to_string(k + 1) +
                                      (settings.repeats > 1 ? " (repeat " + std::to_string(r + 1) + ")" : std::string());
            where = which;
            const auto run_start = std::chrono::steady_clock::now();
            CrossValidationProgress progress;
            progress.run = run_number;
            progress.runs = runs;
            progress.fold = k + 1;
            progress.folds = settings.folds;
            progress.repeat = r + 1;
            progress.repeats = settings.repeats;
            progress.kind = result.kind;
            if (callbacks.on_progress) callbacks.on_progress(progress);

            // The fold's steps, with its marks: the model steps fit its
            // training rows (marked 0) and give every row their answer.
            const RemoveAfter fold_step_files{scratch / ("steps_" + std::to_string(run_number))};
            RegisteredUntilEnd made_here;
            const FoldStepsRun ran =
                RunFoldSteps(graph, feeder, policy, r, k, fold_step_files.path, callbacks.should_cancel, made_here);
            if (ran.cancelled) {
                result.cancelled = true;
                return fail("cancelled");
            }
            if (!ran.error.empty()) return fail(which + ": " + ran.error);
            const std::shared_ptr<arrow::Table>& fold_table = ran.table;
            const std::vector<int8_t>& marks = ran.marks;
            if (const std::string refusal = MissingColumnRefusal(*fold_table, *step); !refusal.empty())
                return fail(which + ": " + refusal);
            if (!result.strata_column.empty() && !fold_table->GetColumnByName(result.strata_column))
                return fail(which + ": the Cross-Validation strata column '" + result.strata_column +
                            "' is not a column of the data steps' table: pick one of its columns, or turn By strata off");
            std::vector<int64_t> training, held_out;
            for (size_t row = 0; row < marks.size(); ++row) {
                if (marks[row] == kFoldHeldOut) held_out.push_back(static_cast<int64_t>(row));
                else if (marks[row] == kFoldTrain || marks[row] == kFoldValidation) training.push_back(static_cast<int64_t>(row));
            }
            if (training.empty() || held_out.empty())
                return fail(which + " has no rows to " + (training.empty() ? "fit on" : "score"));

            CrossValidationRun run;
            run.fold = k + 1;
            run.repeat = r + 1;
            run.train_rows = static_cast<int64_t>(training.size());
            run.val_rows = static_cast<int64_t>(held_out.size());
            std::string error;
            if (!ScoreFittedRows(*fold_table, held_out, *step, result.strata_column,
                                 "its " + std::to_string(held_out.size()) + " held-out rows", run.val, error))
                return fail(which + ": " + error);
            if (time_to_event) {
                // An event column the steps made: the fold's own events, counted
                // here (too few: refused, M7).
                if (!events_at_source) {
                    if (r == 0) result.events += run.val.events;
                    if (const std::string too_few = TooFewEventsReason(settings.folds, run.val.events); !too_few.empty())
                        return fail(which + ": " + too_few);
                }
                if (!run.val.c_index)
                    return fail(which + ": its held-out rows have no pair of rows to compare, so their C-index is not "
                                        "defined: use fewer folds");
            }
            run.note = FitNote(*step, ran.outcomes);
            if (callbacks.on_fold_data) {
                CrossValidationFoldData data;
                data.fold = run.fold;
                data.repeat = run.repeat;
                data.train = TakeRows(fold_table, training, error);
                data.held_out = data.train ? TakeRows(fold_table, held_out, error) : nullptr;
                if (!data.train || !data.held_out) return fail(which + ": " + error);
                data.trained_rows = run.train_rows;
                data.scored_rows = run.val_rows;
                callbacks.on_fold_data(data);
            }
            run.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
            spdlog::info("Cross-validation {} of {} (repeat {} of {}): {} fitted on {} rows, {} held-out rows, {}{}", which,
                         settings.folds, run.repeat, settings.repeats, FittedInLog(*step), run.train_rows, run.val_rows,
                         ScoresText(step->kind, &run.val), run.note.empty() ? std::string() : "; " + run.note);
            if (callbacks.on_run) callbacks.on_run(run);
            result.runs.push_back(std::move(run));
            where.clear();
        }
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.ok = true;
    return result;
}

}  // namespace

CrossValidationOutcome RunFittedModelCrossValidation(const CrossValidationGraph& graph,
                                                     const CrossValidationSettings& settings,
                                                     const CrossValidationCallbacks& callbacks) {
    // As RunCrossValidation: whatever goes wrong inside ends the run with its
    // words and the fold it was in.
    std::string where;
    const auto failed = [&](const std::string& what) {
        CrossValidationOutcome out;
        out.kind = CrossValidationTarget::TimeToEvent;
        if (const auto step = FittedModelStepOf(graph.nodes, graph.links)) {
            out.kind = step->kind;
            out.words = step->Words();
        }
        out.fitted = true;
        out.folds = settings.folds;
        out.repeats = settings.repeats;
        out.error = where.empty() ? what : where + ": " + what;
        return out;
    };
    try {
        return RunFittedFolds(graph, settings, callbacks, where);
    } catch (const std::exception& e) {
        return failed(e.what());
    } catch (...) {
        return failed("an unexpected error stopped the run");
    }
}

AllRowsTable MarkAllRows(const TrainingConfiguration& config, const std::shared_ptr<ArrowDataset>& dataset,
                         const std::string& label_column) {
    AllRowsTable out;
    if (config.is_time_series) {
        out.error = kAllRowsTimeSeriesRefusal;
        return out;
    }
    if (!dataset || !dataset->GetArrowTable()) {
        out.error = "the prepared table is not in memory, and training on all rows marks its rows in memory. Raise the "
                    "data budget (Preferences) or use fewer rows";
        return out;
    }
    std::shared_ptr<arrow::Table> table = dataset->GetArrowTable();
    if (table->schema()->GetFieldIndex(kSplitPartitionColumn) < 0) {
        // A separate Test input holds the test rows, and the folds left none
        // of this table out (GraphTestRows): every row trains.
        auto marked = config.dataset_roles.test.IsSupplied()
                          ? split_partition_detail::AppendPartitionColumn(
                                table, std::vector<int8_t>(static_cast<size_t>(table->num_rows()), kFoldTrain))
                          : AddSplitPartitionColumn(table, SharedSplitOptions(config, label_column, "Train on all rows", table->schema()));
        if (!marked.ok()) {
            out.error = "the training, validation and test split could not be prepared: " + marked.status().message();
            return out;
        }
        table = marked.ValueOrDie();
    }
    auto pooled = JoinValidationToTrain(table);
    if (!pooled.ok()) {
        out.error = "the validation rows could not join the training rows: " + pooled.status().message();
        return out;
    }
    out.table = pooled.ValueOrDie();
    for (const int8_t mark : PartitionValues(out.table)) {
        if (mark == kFoldTrain) ++out.train_rows;
        if (mark == kFoldHeldOut) ++out.test_rows;
    }
    if (out.train_rows == 0) {
        out.error = "the graph's split leaves no training rows";
        out.table.reset();
    }
    return out;
}

void UseAllRows(TrainingConfiguration& config, int epochs) {
    config.epochs = std::max(1, epochs);
    // No validation part: nothing to stop early on or to pick a best epoch by.
    config.early_stopping_patience = 0;
    config.save_best_checkpoint = false;
}

AllRowsSteps PrepareAllRowsSteps(const TrainingConfiguration& config, const CrossValidationGraph& graph,
                                 const std::string& label_column, const std::string& table_name,
                                 const std::function<bool()>& should_cancel) {
    AllRowsSteps out;
    // Before any step runs: the marks it would make do not apply.
    if (config.is_time_series) {
        out.error = kAllRowsTimeSeriesRefusal;
        return out;
    }
    try {
        const int feeder = TrainingInputFeeder(graph.nodes, graph.links);
        const gui::MLNode* fed = training_input::FindNode(graph.nodes, feeder);
        if (!fed || training_input::IsSource(*fed) ||
            !ComputePreparedDataKey(graph.nodes, graph.links, feeder, DataRegistry::Instance(), graph.roots.project)
                 .table_path) {
            out.error = "the data steps before the Data Split do not make a table training on all rows can mark";
            return out;
        }
        TrainingSplitPolicy policy = GraphSplitPolicy(config, graph, label_column);
        policy.all_rows = true;
        const std::filesystem::path scratch = NewFoldsScratch("all_rows_");
        const RemoveAfter remove_after{scratch};
        RegisteredUntilEnd made_here;
        const FoldStepsRun ran =
            RunPolicySteps(graph, feeder, policy, "training on all rows", scratch, should_cancel, made_here);
        if (ran.cancelled) {
            out.cancelled = true;
            out.error = "cancelled";
            return out;
        }
        if (!ran.error.empty()) {
            out.error = ran.error;
            return out;
        }
        // Under the launch's own name, for the launch and for Run Test after
        // it; the steps' own name leaves the registry with made_here.
        if (!DataRegistry::Instance().RegisterArrowTable(ran.table, table_name)) {
            out.error = "the table for training on all rows could not be registered";
            return out;
        }
        out.rows = ran.table->num_rows();
    } catch (const std::exception& e) {
        out.error = e.what();
    }
    return out;
}

AllRowsFit FitFittedModelOnAllRows(const CrossValidationGraph& graph, const std::string& strata_column,
                                   const std::function<bool()>& should_cancel) {
    AllRowsFit out;
    const auto fail = [&out](std::string why) {
        out.ok = false;
        out.error = std::move(why);
        out.table.reset();
        return out;
    };
    try {
        const auto step = FittedModelStepOf(graph.nodes, graph.links);
        if (!step)
            return fail(std::string("fitting on all rows needs a graph whose Data Split's training rows come through a "
                                    "model step it can fit (") +
                        kFittedModelNames + ") and that has no loss");
        out.kind = step->kind;
        out.words = step->Words();
        if (const std::string refusal = FittedStepRefusal(*step); !refusal.empty()) return fail(refusal);
        if (const std::string refusal = StrataRefusal(*step, strata_column); !refusal.empty()) return fail(refusal);
        const int feeder = TrainingInputFeeder(graph.nodes, graph.links);
        const gui::MLNode* source = nullptr;
        if (std::string error; !OneTrainingSource(graph.nodes, graph.links, feeder, source, error)) return fail(error);
        if (!source) return fail("no Data Input feeds the Data Split's training rows");
        // The graph's split as its cross-validation read it; a supplied Test
        // input joins as the test rows.
        auto policy = TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
        if (!policy) return fail("the Data Split's rows cannot be marked (a supplied input with several Data Inputs)");
        policy->all_rows = true;
        const std::filesystem::path scratch = NewFoldsScratch("all_rows_fit_");
        const RemoveAfter remove_after{scratch};
        RegisteredUntilEnd made_here;
        const FoldStepsRun ran =
            RunPolicySteps(graph, feeder, *policy, "fitting on all rows", scratch, should_cancel, made_here);
        if (ran.cancelled) {
            out.cancelled = true;
            return fail("cancelled");
        }
        if (!ran.error.empty()) return fail(ran.error);
        const std::shared_ptr<arrow::Table>& table = ran.table;
        if (const std::string refusal = MissingColumnRefusal(*table, *step); !refusal.empty()) return fail(refusal);
        if (!strata_column.empty() && !table->GetColumnByName(strata_column))
            return fail("the strata column '" + strata_column + "' is not a column of the data steps' table");
        std::vector<int64_t> pool, test;
        for (size_t row = 0; row < ran.marks.size(); ++row) {
            if (ran.marks[row] == kFoldTrain) pool.push_back(static_cast<int64_t>(row));
            else if (ran.marks[row] == kFoldHeldOut) test.push_back(static_cast<int64_t>(row));
        }
        if (pool.empty()) return fail("the graph's split leaves no rows to fit on");
        out.rows = static_cast<int64_t>(pool.size());
        if (step->kind == CrossValidationTarget::TimeToEvent) {
            std::vector<double> pool_events(pool.size(), NAN);
            ColumnNumbersAt(*table->GetColumnByName(step->event_column), 0, pool, pool_events);
            out.events = static_cast<int64_t>(std::count(pool_events.begin(), pool_events.end(), 1.0));
        }
        out.test_rows = static_cast<int64_t>(test.size());
        if (!test.empty()) {
            // The test rows, read as a fold's held-out rows are.
            std::string error;
            if (!ScoreFittedRows(*table, test, *step, strata_column, "the " + std::to_string(test.size()) + " test rows",
                                 out.test, error))
                return fail(error);
            out.test_events = out.test.events;
            out.test_c_index = out.test.c_index;
            out.test_c_index_text = out.test.c_index_text;
            out.strata = out.test.strata;
        }
        out.note = FitNote(*step, ran.outcomes);
        out.table = table;
        out.ok = true;
        spdlog::info("Fit on all rows: {} fitted on {} rows{}; {} test rows, {}{}", FittedInLog(*step), out.rows,
                     step->kind == CrossValidationTarget::TimeToEvent ? " (" + std::to_string(out.events) + " events)"
                                                                      : std::string(),
                     out.test_rows, ScoresText(step->kind, test.empty() ? nullptr : &out.test),
                     out.note.empty() ? std::string() : "; " + out.note);
        return out;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

std::vector<OutcomeColumn> OutcomeColumns(const CrossValidationOutcome& o) {
    const bool curve = std::any_of(o.runs.begin(), o.runs.end(), [](const CrossValidationRun& r) { return r.share < 1.0 - 1e-9; });
    std::vector<OutcomeColumn> columns;
    const auto add = [&](std::string name, bool whole, auto pick) {
        OutcomeColumn column{std::move(name), whole, {}};
        column.values.reserve(o.runs.size());
        for (const auto& r : o.runs) column.values.push_back(pick(r));
        columns.push_back(std::move(column));
    };
    const auto whole = [](int64_t v) { return static_cast<double>(v); };
    add("repeat", true, [&](const CrossValidationRun& r) { return whole(r.repeat); });
    add("fold", true, [&](const CrossValidationRun& r) { return whole(r.fold); });
    add("share", false, [](const CrossValidationRun& r) { return r.share; });
    add("train_rows", true, [&](const CrossValidationRun& r) { return whole(r.train_rows); });
    add("val_rows", true, [&](const CrossValidationRun& r) { return whole(r.val_rows); });
    if (o.validation_part) {
        add("fit_val_rows", true, [&](const CrossValidationRun& r) { return whole(r.fit_val_rows); });
        add("best_epoch", true, [&](const CrossValidationRun& r) { return whole(r.best_epoch); });
        if (o.kind != CrossValidationTarget::TimeToEvent)
            add("best_val_loss", false, [](const CrossValidationRun& r) { return r.best_val_loss.value_or(NAN); });
    }
    const auto scores = [&](const std::string& prefix, const CrossValidationScores CrossValidationRun::*part) {
        if (o.kind == CrossValidationTarget::TimeToEvent) {
            add(prefix + "events", true, [&](const CrossValidationRun& r) { return whole((r.*part).events); });
            add(prefix + "c_index", false, [&](const CrossValidationRun& r) { return (r.*part).c_index.value_or(NAN); });
            // One column per stratum any run scored, by name.
            std::vector<std::string> names;
            for (const auto& r : o.runs)
                for (const auto& s : (r.*part).strata)
                    if (std::find(names.begin(), names.end(), s.stratum) == names.end()) names.push_back(s.stratum);
            std::sort(names.begin(), names.end());
            for (const auto& name : names)
                add(prefix + "c_index_" + name, false, [&](const CrossValidationRun& r) {
                    for (const auto& s : (r.*part).strata)
                        if (s.stratum == name) return s.index.value_or(NAN);
                    return static_cast<double>(NAN);
                });
            return;
        }
        const bool numbers = o.kind == CrossValidationTarget::Numbers;
        add(prefix + (numbers ? "mae" : "accuracy"), false,
            [&](const CrossValidationRun& r) { return numbers ? (r.*part).mae : (r.*part).accuracy; });
        add(prefix + (numbers ? "rmse" : "macro_f1"), false,
            [&](const CrossValidationRun& r) { return numbers ? (r.*part).rmse : (r.*part).macro_f1; });
        // A fitted classifier gives a label, not probabilities: no loss.
        if (!numbers && o.fitted) return;
        add(prefix + (numbers ? "r2" : "loss"), false,
            [&](const CrossValidationRun& r) { return numbers ? (r.*part).r2 : (r.*part).loss; });
    };
    scores("val_", &CrossValidationRun::val);
    if (o.kind == CrossValidationTarget::TimeToEvent && o.validation_part)
        add("best_val_c_index", false, [](const CrossValidationRun& r) { return r.best_val_c_index.value_or(NAN); });
    if (curve) scores("train_", &CrossValidationRun::train);
    // A fitted-model graph trained nothing: no epochs.
    if (!o.fitted) add("epochs", true, [&](const CrossValidationRun& r) { return whole(r.epochs); });
    add("seconds", false, [](const CrossValidationRun& r) { return r.seconds; });
    return columns;
}

std::shared_ptr<arrow::Table> CrossValidationTable(const CrossValidationOutcome& o) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& column : OutcomeColumns(o)) {
        std::shared_ptr<arrow::Array> array;
        if (column.whole) {
            arrow::Int64Builder builder;
            for (const double v : column.values)
                if (!builder.Append(static_cast<int64_t>(std::llround(v))).ok()) return nullptr;
            if (!builder.Finish(&array).ok()) return nullptr;
        } else {
            arrow::DoubleBuilder builder;
            for (const double v : column.values)
                if (!(std::isfinite(v) ? builder.Append(v) : builder.AppendNull()).ok()) return nullptr;
            if (!builder.Finish(&array).ok()) return nullptr;
        }
        fields.push_back(arrow::field(column.name, column.whole ? arrow::int64() : arrow::float64()));
        arrays.push_back(array);
    }
    return arrow::Table::Make(arrow::schema(fields), arrays);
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
