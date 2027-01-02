#pragma once

#include "concordance_index.h"
#include "graph_compiler.h"
#include "metric_learning_metrics.h"
#include "pair_scores.h"
#include "run_measure.h"
#include "dataset_batcher.h"
#include "test_dataset_selection.h"
#include "training_recipe.h"
#include "executable_model.h"
#include <cyxwiz/tensor.h>
#include <cyxwiz/device.h>
#include <cyxwiz/sequential.h>

#include <map>
#include <set>
#include <cyxwiz/loss.h>
#include <cyxwiz/model_evaluation.h>
#include <functional>
#include <atomic>
#include <cmath>
#include <mutex>
#include <memory>
#include <vector>
#include <string>
#include <chrono>
#include <optional>

namespace cyxwiz {

class RunObjective;  // training_pass.h
struct TrainingStepInput;  // training_pass.h
struct MetricEvaluation;  // metric_learning_evaluation.h

class ArrowDataset;
class ParquetBackedDataset;

/**
 * Per-class metrics for detailed analysis
 */
struct ClassMetrics {
    int class_id = 0;
    std::string class_name;
    // 64-bit counts (TOFIX242 2.2e): a test set may pass 2^31 rows
    int64_t true_positives = 0;
    int64_t false_positives = 0;
    int64_t false_negatives = 0;
    float precision = 0.0f;
    float recall = 0.0f;
    float f1_score = 0.0f;
    int64_t support = 0;  // Number of actual samples in this class
};

/**
 * Confusion matrix for classification results
 */
struct ConfusionMatrix {
    int num_classes = 0;
    std::vector<std::vector<int64_t>> matrix;  // [actual][predicted]
    std::vector<std::string> class_names;

    void Resize(int n);
    void Add(int actual, int predicted);
    float GetAccuracy() const;
    int64_t GetTotal() const;
};

// What Run Test says of a graph that reads several inputs (the Data Loader's
// pins, TOFIX251 251.13): the pass's loss and accuracy are kept, the
// per-row results are not.
inline constexpr const char* kTestRowsNotKept =
    "Per-row results are not kept for a graph that reads several inputs: the loss and accuracy cover every row.";
// The same of a model that gives sound (TOFIX251 251.21d).
inline constexpr const char* kTestSoundsNotKept =
    "The cleaned clips are not kept: the loss and the gain cover every clip.";

// The same of a model that compares pairs (Matching Pairs Loss).
inline constexpr const char* kTestPairsNotKept =
    "Per-row results are not kept for a graph that reads several inputs: the loss and the recalls cover every pair.";

// One loss of a graph with several (TOFIX251 251.15): its label, its weight
// in the total and its test loss.
struct TestLossPart {
    std::string label;
    float weight = 1.0f;
    float loss = 0.0f;
};

/**
 * Testing metrics computed during evaluation
 */
struct TestingMetrics {
    // Progress
    int current_batch = 0;
    int total_batches = 0;
    int64_t total_samples = 0;
    int batch_limit = 0;      // > 0: a quick test that stops after this many batches
    bool partial = false;     // true when the quick test stopped before the end
    int64_t correct_predictions = 0;

    // Whose weights were tested ("the best validation checkpoint, epoch 26",
    // ActiveModelWords) and the data's name, for the results' first line.
    // Empty: not known, as for results read from a file.
    std::string tested_model, tested_dataset;

    // Overall metrics
    float test_loss = 0.0f;  // with several losses, their total (each times its weight)
    // A graph with several losses: each loss's test loss, in the losses'
    // order, and what the single figures and per-row results are (the first
    // loss's). Empty with one loss.
    std::vector<TestLossPart> loss_parts;
    std::string loss_parts_note;
    float test_accuracy = 0.0f;
    float macro_precision = 0.0f;
    float macro_recall = 0.0f;
    float macro_f1 = 0.0f;
    float weighted_f1 = 0.0f;
    bool regression_mode = false;
    bool causal_lm_mode = false;
    // The model's own measure (run_measure.h: a time-to-event model's C-index)
    // and its value over the test rows; null: none.
    std::shared_ptr<const RunMeasure> measure;
    RunMeasureValue test_measure;
    // A time-to-event model (Cox Loss, TOFIX269 269.1), scored by its C-index
    // (the measure). No accuracy or class results.
    bool time_to_event_mode = false;
    // The test counted right and wrong answers: an accuracy, a confusion
    // matrix and per-class results.
    bool Classifies() const {
        return !causal_lm_mode && !regression_mode && !MeasuredInsteadOfAccuracy(measure);
    }
    // Each stratum's C-index (by name) and the events among the test rows
    // (cross-validation's per-fold results, TOFIX272 272.2).
    std::vector<StratumConcordance> test_c_index_strata;
    size_t test_events = 0;
    size_t batches_without_event = 0;
    // Each test row's risk (the model's log risk; higher = the event sooner),
    // in row_ids order, for the per-row export (TOFIX269 269.4).
    std::vector<double> risks;
    // Preference Loss (DPO) on token-window pairs: test_loss is the pair
    // loss; the mean margin and the reward accuracy over the pairs tested.
    bool preference_mode = false;
    float test_margin = 0.0f;
    float test_reward_accuracy = 0.0f;
    size_t preference_pairs = 0;
    float test_mae = 0.0f;
    float test_rmse = 0.0f;
    size_t total_target_values = 0;
    // Metric-learning model (TOFIX140 A5): accuracy, confusion matrix and
    // per-class metrics are those of a 1-NN classifier over the test rows
    // (each row takes the class of its nearest other row); the Pair /
    // Retrieval Metrics nodes add their results.
    bool metric_learning_mode = false;
    std::optional<PairMetricResult> pair_metrics;
    std::optional<RetrievalMetricResult> retrieval_metrics;
    // Pair Metrics over every pair of the test rows: the equal error rate (the
    // model's measure) and the pairs counted by their scores.
    std::optional<PairScores> pair_scores;
    // Why the test kept no per-row results at all (a graph that reads several
    // inputs, TOFIX251 251.13: its loss and accuracy only, kTestRowsNotKept);
    // empty when it kept them.
    std::string rows_note;

    // Detailed results
    ConfusionMatrix confusion_matrix;
    std::vector<ClassMetrics> per_class_metrics;

    // Raw predictions (for detailed analysis)
    std::vector<int> predictions;
    std::vector<int> ground_truth;
    std::vector<float> confidences;
    // Regression: the true and predicted targets per sample, row-major
    // [samples][regression_width]; empty when the test set has too many
    // values to keep (regression_note says so).
    std::vector<float> regression_truth;
    std::vector<float> regression_predictions;
    int regression_width = 0;
    std::string regression_note;
    static constexpr size_t kMaxRegressionValues = 20'000'000;  // a side, about 80 MB
    // Each row's own error, where the model's answer is a row of numbers or a
    // picture (TOFIX222): the root of its mean squared difference, so the mean
    // of their squares is test_rmse's. Kept for every row, its values (above)
    // only up to kMaxKeptRowValues of them; empty for any other answer.
    std::vector<float> row_errors;
    static constexpr size_t kMaxKeptRowValues = 128;
    // The dataset row of each sample (as Batch::row_ids), in the table named
    // source_dataset; empty when the test batcher does not report rows.
    std::vector<int64_t> row_ids;
    // Each sample's file (images: the image file, TOFIX178 1.5), when the
    // source names them; empty otherwise.
    std::vector<std::string> row_files;
    std::string source_dataset;

    // Per-sample class probabilities, row-major [total_samples][probability_classes]
    // (binary: P(class 0), P(class 1)), kept for the ROC / PR curves. Empty when
    // the test set is too large to keep them; curves_note then says so.
    std::vector<float> class_probabilities;
    int probability_classes = 0;
    // ROC and precision-recall over the test set, on the device at the end:
    // binary - the positive class (1); multi-class - one-vs-rest per class,
    // skipping a class the test set has no sample of. curves_note says why
    // there are no curves, or which classes were skipped.
    std::optional<ROCCurveData> roc;
    std::optional<PRCurveData> pr;
    std::string curves_note;

    // Run Test checks the next write before reading any optional row data.
    // A rejected table releases its buffers and stays disabled for the pass.
    bool CheckCurveBudget(size_t classes);
    bool CheckRegressionBudget(size_t rows, size_t width,
                               const char* reason = "Per-row results skipped because the test set has too many values to keep");
    void DiscardRegressionRows(const char* reason);

    // Model inputs of some test samples, for the Model window's Explain
    // (TOFIX129 D11): every wrong prediction and the first kKeptFirstSamples,
    // while they fit in kKeptInputBytes. Each is one row as the model reads
    // it (an image model's [H, W, C] row, before the batch wrap).
    struct KeptInput {
        int sample = 0;  // index into predictions / ground_truth (a sample past INT_MAX is not kept)
        std::vector<float> values;
    };
    static constexpr int kKeptFirstSamples = 64;
    static constexpr size_t kKeptInputBytes = 64ull * 1024 * 1024;
    std::vector<KeptInput> kept_inputs;
    size_t kept_input_bytes = 0;
    // [H, W, C] of a kept input when the model reads images; empty for rows.
    std::vector<size_t> kept_input_shape;

    // Each weight layer's features of every test sample, for the Model
    // window's Projector (TOFIX129 D11; layer stacks): the output of the
    // layer's activation (the layer itself when none follows), an image
    // layer averaged over its height and width (one value per channel);
    // row-major [samples, width]. A layer is dropped whole when it would
    // pass kLayerFeatureBytes.
    struct LayerFeatures {
        size_t layer = 0;  // the weight layer's index (the N of "layerN")
        size_t width = 0;
        std::vector<float> values;
    };
    static constexpr size_t kLayerFeatureBytes = 64ull * 1024 * 1024;
    std::vector<LayerFeatures> layer_features;
    std::string layer_features_note;
    // Rejecting an oversized batch also drops this layer's earlier rows.
    bool CheckLayerBudget(size_t layer, size_t samples, size_t width);
    // The model's kept decision this test applied (threshold, calibration),
    // in words; empty when none.
    std::string decision_applied;
    bool decision_calibrated = false;  // the probabilities above are calibrated

    // Timing
    float total_time_seconds = 0.0f;
    float samples_per_second = 0.0f;

    // State
    bool is_testing = false;
    bool is_complete = false;
    std::string status_message;
};

/**
 * Callback types for testing progress
 */
// The end of a classifier test: per-class precision / recall / F1 from the
// confusion matrix (a class without a name gets "Class N"), the macro and
// support-weighted averages, accuracy, and the ROC / precision-recall curves
// from the kept class probabilities. A test run and a test read back from its
// per-row table (test_predictions_metrics.h) both finish with it, so every
// view shows the same numbers.
void FinishClassifierMetrics(TestingMetrics& m);

// One class against the rest (TOFIX129 D4: the positive class of Results >
// Test's curves and threshold): its ROC and precision-recall curves and how
// many test samples are of it. Two classes: class 1's are the run's own
// curves, class 0's are worked out on the device from P(class 0). More
// classes: the run's one-vs-rest curves. False with `error` when the run
// kept no class scores or the class has no curve (no sample of it).
struct ClassCurves {
    ROCCurveData roc;
    PRCurveData pr;
    int positives = 0;
    int negatives = 0;
};
bool CurvesForClass(const TestingMetrics& m, int positive, ClassCurves& out, std::string& error);

// A regression test's R-squared: 1 - SSE / SST per target over the kept rows,
// averaged over the targets (scikit-learn's r2_score); NaN when no rows were
// kept or a target is constant.
double RegressionRSquared(const TestingMetrics& m);

// running_accuracy: the pass's accuracy so far, read on the report cadence
// (the first batch, every log interval, the last).
using TestBatchCallback = std::function<void(int batch, int total, float running_accuracy)>;
using TestCompleteCallback = std::function<void(const TestingMetrics&)>;

/**
 * TestExecutor - Runs inference on test data and computes metrics
 *
 * The test pass is training's evaluation (TOFIX242 2.3e, training_pass.h):
 * the same forward, loss weight and device sums, so Run Test's loss, accuracy,
 * MAE and RMSE mean what the run's validation and test numbers mean. Beside
 * them it keeps the per-row results (predictions, confusion matrix, curves,
 * kept inputs), read from each batch's output.
 */
class TestExecutor {
public:
    // The test role a run's recipe builds (Run Test: the recipe ResolveRun
    // picks for the graph's data, TrainingRecipe::make_test), built on the
    // testing thread.
    TestExecutor(TrainingConfiguration config, TestRoleBuilder test_role);
    // A table's test part, or every row of it (EntireProvidedDataset).
    TestExecutor(TrainingConfiguration config,
                 std::shared_ptr<ArrowDataset> arrow_dataset,
                 std::string label_column,
                 TestDatasetScope dataset_scope);
    TestExecutor(TrainingConfiguration config,
                 std::shared_ptr<ParquetBackedDataset> parquet_dataset,
                 std::string label_column,
                 TestDatasetScope dataset_scope);

    ~TestExecutor();

    /**
     * Run testing (blocking - should be called from a background thread)
     * @param batch_size Batch size for inference
     * @param batch_cb Callback for each batch (optional)
     * @param complete_cb Callback when testing completes (optional)
     */
    void Test(
        int batch_size,
        TestBatchCallback batch_cb = nullptr,
        TestCompleteCallback complete_cb = nullptr
    );

    /**
     * Stop testing (thread-safe, cooperative cancellation)
     */
    void Stop();
    // Quick test (TOFIX129 G3): stop after this many batches, 0 = all.
    void SetBatchLimit(int batches) { batch_limit_ = batches; }

    /**
     * Check if testing is currently running
     */
    bool IsTesting() const { return is_testing_.load(); }

    /**
     * Get current testing metrics (thread-safe)
     */
    TestingMetrics GetMetrics() const;

    /**
     * Set a pre-trained model for testing
     * If not set, will build model from config
     */
    // Pass the recorded owner when handing off from a different thread.
    // Omitting it means the calling thread owns the supplied model's tensors.
    // Any trained model: sequential or a graph with branches (TOFIX157).
    void SetModel(std::shared_ptr<IExecutableModel> model,
                  std::optional<ProcessDeviceSelection> model_device = std::nullopt);
    // A layer stack someone else holds (shared, not copied).
    void SetModel(std::shared_ptr<SequentialModel> model,
                  std::optional<ProcessDeviceSelection> model_device = std::nullopt);

    // The run that trained the model (TOFIX242 2.4e, owner Q16): the test is
    // refused when the graph changed since (TrainedGraphChange: the loss,
    // its settings, the output width, the target form, Normalize, the
    // excluded columns), or when the training data's Train rows now give
    // other classes than the run's; it reads the run's classes and builds
    // its loss from the run's settings and class weights. Not set (a model
    // loaded from a file): the label policy is rebuilt from the training
    // data's Train rows, as training made it, and the log says so (Q17).
    void SetTrainedRun(TrainedRun trained) { trained_ = std::move(trained); }

    /**
     * Get the testing configuration
     */
    const TrainingConfiguration& GetConfig() const { return config_; }

private:
    // The manager owns its executor exclusively. After the blocking Test
    // returns (or unwinds), it consumes the result before destroying it.
    friend class TestManager;
    TestingMetrics TakeMetrics();

    TrainingConfiguration config_;
    TestRoleBuilder test_role_;
    // A row id's file (images), from the built test role.
    std::function<std::string(int64_t row)> row_file_;
    std::vector<std::string> class_names_;  // the test role's, else the label policy's
    std::optional<TrainedRun> trained_;     // SetTrainedRun
    // The label policy the test reads (the trained run's, else the one the
    // test role rebuilt); null: no class label.
    std::shared_ptr<const LabelPolicy> labels_;

    // Thread safety
    std::atomic<bool> is_testing_{false};
    std::atomic<bool> stop_requested_{false};
    int batch_limit_ = 0;

    mutable std::mutex metrics_mutex_;
    TestingMetrics metrics_;

    // Model and loss (no optimizer needed for testing)
    std::shared_ptr<IExecutableModel> model_;
    std::optional<ProcessDeviceSelection> model_device_;
    std::unique_ptr<Loss> loss_;
    // Every loss of the graph with its weight (TOFIX251 251.15); loss_ is its first.
    std::unique_ptr<RunObjective> objective_;

    // Internal methods

    /**
     * Initialize testing components
     */
    bool Initialize(int batch_size);
    // The label policy of the built test role, checked against the trained
    // run's (throws when its classes differ).
    std::shared_ptr<const LabelPolicy> TestLabels(const TestRoleBatcher& role) const;
    void TestImpl(int batch_size, TestBatchCallback batch_cb, TestCompleteCallback complete_cb);
    void TestCausalSequence(TestRoleBatcher role, int batch_size, TestBatchCallback batch_cb,
                            TestCompleteCallback complete_cb);

    /**
     * Build model from configuration if not already set
     */
    bool BuildModelFromConfig();

    // The per-row results of one batch from its output (predictions, the
    // confusion matrix, curves, kept inputs; a regression's rows while kept).
    void KeepRowResults(const TrainingStepInput& step, const Tensor& predictions);
    // The same of an answer that is a row of numbers or a picture of the batch.
    void KeepAnsweredRows(const TrainingStepInput& step, const Tensor& predictions);
    // Records the Projector's layer features during the batch's forward pass
    // (classifiers on a layer stack).
    void WatchLayerFeatures(bool on);
    std::map<size_t, size_t> feature_layer_of_module_;  // module whose output is recorded -> its weight layer
    std::set<size_t> dropped_feature_layers_;            // layers too large to keep this test
    // Metric-learning models: the loss over the builder's pairs / triplets and
    // the 1-NN / Pair / Retrieval evaluation of the test rows.
    void TestMetricLearning(IBatcher& rows, int batch_size);
    // The Pair / Retrieval Metrics of any other model, over the layer they
    // read; the only results when the Test classes are not in Train.
    void TestRowMetrics(IBatcher& rows, int batch_size, const TestBatchCallback& batch_cb);
    MetricEvaluation EvaluateTestRows(IBatcher& rows, int batch_size, bool nearest_neighbours,
                                      const TestBatchCallback& batch_cb);
    void KeepRowMetrics(const MetricEvaluation& evaluation, TestingMetrics& m) const;

    /**
     * Update metrics (thread-safe)
     */
    void UpdateMetrics(const std::function<void(TestingMetrics&)>& updater);

    /**
     * Check if we should stop (for cooperative cancellation)
     */
    bool ShouldStop() const { return stop_requested_.load(); }
};

} // namespace cyxwiz
