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

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class ArrowDataset;
class ParquetBackedDataset;
class SparseFeatureDataset;
struct LabelPolicy;
struct SequenceArrowBatcherBuildResult;

// The run that trained the model Run Test scores (TOFIX242 2.4e, owner Q16):
// kept with a model trained in this session (TrainingManager's
// ActiveModelInfo) and by a run's own scoring (cross validation's folds). A
// model loaded from a file has none: Run Test then rebuilds the label policy
// from the training data's Train rows, as training made it (owner Q17).
struct TrainedRun {
    // The configuration the model trained with: Run Test refuses a graph
    // whose loss, output width or target form changed since
    // (TrainedGraphChange), and builds its loss from this one's settings.
    TrainingConfiguration config;
    // The run's label policy (its classes, their numbering and the loss's
    // balanced class weights); null: the run read no class label.
    std::shared_ptr<const LabelPolicy> labels;
};

// What changed in `now` (the graph as compiled for Run Test) since the
// trained run: the loss or its settings, the output width, the One-Hot
// node's class count, the targets the loss reads, Normalize, the columns
// kept out of the features or a setting of the audio feature node; empty when
// nothing did. Every one of them makes the test read other values or targets,
// or score with another loss, than the model trained on. A sequence graph's width is its vocabulary, built when it
// trains: not compared (its Run Test checks the vocabulary); its
// ignore_index (RunIgnoreIndex) is.
std::string TrainedGraphChange(const TrainingConfiguration& trained, const TrainingConfiguration& now);
// The recordings a test reads, once `config` knows their rate, against the trained
// run's: the graph's own settings were compared before. Throws when they differ.
void CheckTrainedRecordings(const TrainedRun* trained, const TrainingConfiguration& config);
// Why a model trained with a split that keeps the rows of each value of `kept`
// together cannot be tested on one that keeps those of `now` (its test part
// would hold rows it trained on, or lack some); empty when they are the same.
std::string SplitGroupChange(const std::string& kept, const std::string& now);
// Run Test reads the rows that the run left out: the Data Split it trained with
// in place of the one `config`, compiled from today's graph, has. Says what it
// does when they differ; empty when they are the same.
std::string TakeTrainedSplit(const TrainingConfiguration& trained, TrainingConfiguration& config);

// The batcher a run's held-out test reads, for Run Test (TOFIX242 2.3e): the
// recipe's own test role, built as the run's batchers are, so Run Test scores
// the rows the run left out (or the supplied Test dataset) through the same
// steps. Row data or token windows; the phase it is read in is set.
struct TestRoleBatcher {
    std::shared_ptr<IBatcher> rows;
    std::shared_ptr<IBatcher> sequences;
    std::vector<std::string> id_to_label;  // the sequence batcher's labels
    size_t token_vocabulary = 0;           // the sequence batcher's token vocabulary size
    std::vector<std::string> class_names;  // the label's classes, when the data names them
    // The label policy the batches read their classes through: the Train
    // rows' (made as training made it), or the trained run's for data with
    // no Train rows of its own (a table read whole); null: no class label.
    std::shared_ptr<const LabelPolicy> labels;
    // The table the batches' row ids count rows of (an image dataset's index),
    // and a row id's file; empty / unset when rows have neither.
    std::string source_dataset;
    std::function<std::string(int64_t row)> row_file;
};
// Builds the test role on the testing thread once the batch size is known;
// may finish `config` as the run's make does (input size, audio features).
// `trained`: the run that trained the model (null: not kept); data read
// whole as the Test set (a table given as Test, a wired Test image or audio
// set) has no Train rows of its own and reads its classes through the
// trained run's policy. `stopped`: the test's Stop; a builder that prepares
// its data first (an audio set's prepared recordings) checks it and throws when
// it answers yes. Throws std::runtime_error with the reason when there is no
// test part.
using TestRoleBuilder = std::function<TestRoleBatcher(TrainingConfiguration& config, int batch_size,
                                                      const TrainedRun* trained, const std::function<bool()>& stopped)>;

struct TrainingRecipe {
    std::string task_name = "Training Model";
    std::string start_message = "Training from Node Graph";
    std::function<std::unique_ptr<TrainingExecutor>(TrainingConfiguration config, int batch_size, std::string& error)>
        make;
    TestRoleBuilder make_test;  // the run's test role (Run Test)
    std::string error;  // why there is no recipe (make is empty)

    // These are the actual handles captured by make(), never another registry
    // lookup. Empty for a lazy search, an ambiguous binding or an unsupported reader.
    struct ReplayInput {
        std::string name, role, label;
        std::shared_ptr<ArrowDataset> table;
        std::shared_ptr<ParquetBackedDataset> stream;
        std::shared_ptr<const SparseFeatureDataset> sparse{};
        // Only engine-hosted readers need a callback. Compute on the worker,
        // using the same immutable entry as make(), never a stored path.
        using MediaProof = std::function<std::string(const std::filesystem::path&, const std::function<bool()>&,
                                                     std::string& content, std::string& folder)>;
        MediaProof media{};
        std::string kind{};
    };
    std::vector<ReplayInput> replay_inputs;
    // Input settings that affect window creation, in addition to the graph.
    std::string replay_sequence;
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

// In-memory and disk-backed tables, read by the executor's own batchers; one in
// memory whose Data Loader gives its rows by pins with names
// (TrainingConfiguration::loader_pins) by pins_batcher.h's.
TrainingRecipe ArrowTrainingRecipe(std::shared_ptr<ArrowDataset> dataset, std::string label_column);
TrainingRecipe ParquetTrainingRecipe(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column);
// A table's test role: the run's own test part (the batchers training builds,
// its label policy from the Train rows), or with EntireProvidedDataset every
// row of the table (a fold's rows, a table given as Test), read through the
// trained run's label policy; with no trained run kept, a table whose labels
// would need numbering (texts, numbers outside 0..K-1) is refused, since no
// Train rows tell its classes. A sequence graph reads the table's token
// windows.
TestRoleBuilder ArrowTestRole(std::shared_ptr<ArrowDataset> dataset, std::string label_column,
                              TestDatasetScope scope = TestDatasetScope::ConfiguredTestSplit);
TestRoleBuilder ParquetTestRole(std::shared_ptr<ParquetBackedDataset> dataset, std::string label_column,
                                TestDatasetScope scope = TestDatasetScope::ConfiguredTestSplit);

// Role batchers built when the run is made; the builder may finish `config`.
using ResolvedBatchersBuilder = std::function<bool(TrainingConfiguration& config, int batch_size,
                                                   RoleBatchers& batchers, std::string& error)>;
TrainingRecipe ResolvedBatchersTrainingRecipe(ResolvedBatchersBuilder build, std::string task_name,
                                              std::string start_message);
// The test role of role batchers as a recipe builds them (its test batcher in
// its test phase; refused when the run has no test part).
TestRoleBatcher TestRoleOf(const RoleBatchers& batchers);

// Sequence batches (token / tag windows), built for the run's batch size.
using SequenceBatcherBuilder =
    std::function<bool(TrainingConfiguration& config, int batch_size, std::unique_ptr<IBatcher>& batcher,
                       std::vector<std::string>& id_to_label, std::string& error)>;
// The test role of built token windows: the test phase, or with `whole`
// every window (a table given as Test). Throws the build's error.
TestRoleBatcher SequenceTestRole(SequenceArrowBatcherBuildResult&& built, bool whole);
// make_test: the run's test windows (built without changing the model's
// frozen vocabulary in the configuration).
TrainingRecipe SequenceTrainingRecipe(SequenceBatcherBuilder build, TestRoleBuilder make_test = {});

}  // namespace cyxwiz
