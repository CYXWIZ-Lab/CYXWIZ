#pragma once

// How to build one training run over prepared data (TOFIX178 trial runner).
// Train starts a recipe through TrainingManager::StartTrainingRecipe; a
// hyperparameter or architecture search builds a fresh TrainingExecutor from
// the same recipe for every trial, so a trial reads the data the way Train
// does, for every kind of data. `make` finishes the configuration where the
// data decides it (input size, class weights, audio feature shape) and builds
// the executor; it returns null with `error` set when it cannot.
//
// Part of the training core, so the Engine and a headless job build their
// runs from the same recipes (run_resolver.h picks the recipe). The recipes
// for the datasets only the Engine hosts are in media_training_recipe.h.

#include "test_dataset_selection.h"
#include "training_executor.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class ArrowDataset;
class ParquetBackedDataset;
class ISequenceBatcher;
struct SequenceArrowBatcherBuildResult;

// The batcher a run's held-out test reads, for Run Test (TOFIX242 2.3e): the
// recipe's own test role, built as the run's batchers are, so Run Test scores
// the rows the run left out (or the supplied Test dataset) through the same
// steps. Row data or token windows; the phase it is read in is set.
struct TestRoleBatcher {
    std::shared_ptr<IBatcher> rows;
    std::shared_ptr<ISequenceBatcher> sequences;
    std::vector<std::string> id_to_label;  // the sequence batcher's labels
    size_t token_vocabulary = 0;           // the sequence batcher's token vocabulary size
    std::vector<std::string> class_names;  // the label's classes, when the data names them
    // The table the batches' row ids count rows of (an image dataset's index),
    // and a row id's file; empty / unset when rows have neither.
    std::string source_dataset;
    std::function<std::string(int64_t row)> row_file;
};
// Builds the test role on the testing thread once the batch size is known;
// may finish `config` as the run's make does (input size, audio features).
// Throws std::runtime_error with the reason when there is no test part.
using TestRoleBuilder = std::function<TestRoleBatcher(TrainingConfiguration& config, int batch_size)>;

struct TrainingRecipe {
    std::string task_name = "Training Model";
    std::string start_message = "Training from Node Graph";
    std::function<std::unique_ptr<TrainingExecutor>(TrainingConfiguration config, int batch_size, std::string& error)>
        make;
    TestRoleBuilder make_test;  // the run's test role (Run Test)
    std::string error;  // why there is no recipe (make is empty)

    explicit operator bool() const { return static_cast<bool>(make); }
};

TrainingRecipe FailedTrainingRecipe(std::string error);

// A recipe from its parts. Its `make` first clamps the worker count to the
// platform, so every kind of data runs with a count this machine has.
TrainingRecipe MakeTrainingRecipe(
    std::string task_name, std::string start_message,
    std::function<std::unique_ptr<TrainingExecutor>(TrainingConfiguration config, int batch_size, std::string& error)>
        make,
    TestRoleBuilder make_test = {});

// In-memory and disk-backed tables, read by the executor's own batchers.
TrainingRecipe ArrowTrainingRecipe(std::shared_ptr<ArrowDataset> dataset, std::string label_column);
TrainingRecipe ParquetTrainingRecipe(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column);
// A table's test role: the run's own test part (the batchers training builds),
// or with EntireProvidedDataset every row of the table (a fold's rows, a
// table given as Test). A sequence graph reads the table's token windows.
TestRoleBuilder ArrowTestRole(std::shared_ptr<ArrowDataset> dataset, std::string label_column,
                              TestDatasetScope scope = TestDatasetScope::ConfiguredTestSplit);
TestRoleBuilder ParquetTestRole(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column,
                                TestDatasetScope scope = TestDatasetScope::ConfiguredTestSplit);

// Role batchers built when the run is made; the builder may finish `config`.
using ResolvedBatchersBuilder = std::function<bool(TrainingConfiguration& config, int batch_size,
                                                   ResolvedExternalBatchers& batchers, std::string& error)>;
TrainingRecipe ResolvedBatchersTrainingRecipe(ResolvedBatchersBuilder build, std::string task_name,
                                              std::string start_message);
// The test role of role batchers as a recipe builds them (its test batcher in
// its test phase; refused when the run has no test part).
TestRoleBatcher TestRoleOf(const ResolvedExternalBatchers& batchers);

// Sequence batches (token / tag windows), built for the run's batch size.
using SequenceBatcherBuilder =
    std::function<bool(TrainingConfiguration& config, int batch_size, std::unique_ptr<ISequenceBatcher>& batcher,
                       std::vector<std::string>& id_to_label, std::string& error)>;
// The test role of built token windows: the test phase, or with `whole`
// every window (a table given as Test). Throws the build's error.
TestRoleBatcher SequenceTestRole(SequenceArrowBatcherBuildResult&& built, bool whole);
// make_test: the run's test windows (built without changing the model's
// frozen vocabulary in the configuration).
TrainingRecipe SequenceTrainingRecipe(SequenceBatcherBuilder build, TestRoleBuilder make_test = {});

}  // namespace cyxwiz
