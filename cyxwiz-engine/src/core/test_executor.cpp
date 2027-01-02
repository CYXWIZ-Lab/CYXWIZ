#include "test_executor.h"
#include "execution_device_context.h"
#include "run_execution_device.h"
#include "sequence_length_readers.h"
#include "class_part_counts.h"
#include "table_feature_order.h"
#include "metric_learning_evaluation.h"
#include "metric_learning_sampling.h"
#include "spatial_sequential_head.h"
#include "classification_decision.h"
#include "input_as_answer.h"
#include "part_reader.h"
#include "label_policy.h"
#include "model_builder.h"
#include "training_pass.h"
#include "training_trace_collector.h"
#include <cyxwiz/neural_provider_dispatch.h>

#include <arrayfire.h>

#include <algorithm>
#include <iterator>
#include <cstdint>
#include <spdlog/spdlog.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz {

// ============================================================================
// TestExecutor Implementation
// ============================================================================

namespace {

// A row pass has no tag labels (PassMetrics reads them for token tagging).
const std::vector<std::string> kNoTagLabels;

// Read the pass's sums on the first batch, every log interval and the last,
// as training reports (the progress shown while the test runs).
bool ReportsTestBatch(const TrainingConfiguration& config, int batch, int total, bool last) {
    if (batch <= 1 || last || (total > 0 && batch >= total)) return true;
    return config.log_interval > 0 && batch % config.log_interval == 0;
}

}  // namespace

TestExecutor::TestExecutor(TrainingConfiguration config, TestRoleBuilder test_role)
    : config_(std::move(config))
    , test_role_(std::move(test_role))
{
    spdlog::info("TestExecutor: Created with {} layers, input_size={}, output_size={}",
                 config_.layers.size(), config_.input_size, config_.output_size);
}

TestExecutor::TestExecutor(
    TrainingConfiguration config,
    std::shared_ptr<ArrowDataset> arrow_dataset,
    std::string label_column,
    TestDatasetScope dataset_scope)
    : TestExecutor(std::move(config), ArrowTestRole(std::move(arrow_dataset), std::move(label_column), dataset_scope))
{
}

TestExecutor::TestExecutor(
    TrainingConfiguration config,
    std::shared_ptr<ParquetBackedDataset> parquet_dataset,
    std::string label_column,
    TestDatasetScope dataset_scope)
    : TestExecutor(std::move(config),
                   ParquetTestRole(std::move(parquet_dataset), std::move(label_column), dataset_scope))
{
}

TestExecutor::~TestExecutor() {
    Stop();
}

namespace {

// The classes as a policy numbers them, in words, for the refusal.
std::string ClassesOf(const LabelPolicy* policy) {
    if (!policy) return "no class label";
    if (policy->classes.empty())
        return policy->num_classes > 0 ? "class numbers 0 to " + std::to_string(policy->num_classes - 1)
                                       : std::string("class numbers");
    std::string shown;
    for (size_t c = 0; c < policy->classes.size() && c < 6; ++c) shown += (c ? ", '" : "'") + policy->classes[c] + "'";
    return shown + (policy->classes.size() > 6 ? ", ..." : "");
}

bool SameClasses(const LabelPolicy* a, const LabelPolicy* b) {
    if (!a || !b) return a == b;
    return a->mode == b->mode && a->num_classes == b->num_classes && a->classes == b->classes;
}

}  // namespace

std::shared_ptr<const LabelPolicy> TestExecutor::TestLabels(const TestRoleBatcher& role) const {
    if (trained_ && role.sequences) {
        // Token windows: TestCausalSequence checks the vocabulary; the trained
        // run's ignore_index is the windows' (TrainedGraphChange compares it).
        return trained_->labels ? trained_->labels : role.labels;
    }
    if (trained_) {
        // The role numbered its classes from the Train rows as training did;
        // the same classes mean the same numbering, and the trained run's
        // policy (its weights) is the one used.
        if (!SameClasses(trained_->labels.get(), role.labels.get()))
            throw std::runtime_error("the training data changed since training: its Train rows give " +
                                     ClassesOf(role.labels.get()) + ", the model trained on " +
                                     ClassesOf(trained_->labels.get()) +
                                     "; train again, or test with the data the model trained on");
        return trained_->labels;
    }
    if (role.labels && !role.sequences)
        spdlog::info("TestExecutor: the model has no label policy kept with it (a model loaded from a file): its "
                     "classes and class weights are rebuilt from the training data's Train rows, as training made "
                     "them ({})",
                     ClassesOf(role.labels.get()));
    return role.labels;
}

void TestExecutor::SetModel(std::shared_ptr<SequentialModel> model,
                            std::optional<ProcessDeviceSelection> model_device) {
    SetModel(model ? std::make_shared<SequentialExecutableModel>(std::move(model)) : nullptr, model_device);
}

void TestExecutor::SetModel(std::shared_ptr<IExecutableModel> model,
                            std::optional<ProcessDeviceSelection> model_device) {
    model_ = std::move(model);
    // A padded batch's lengths reach the layers that read them, as in training
    if (model_) {
        RouteSequenceLengths(*model_, config_);
        GiveNodeEnds(*model_, config_);
    }
    model_device_ = model_device;
    if (model_ && !model_device_) {
        if (const auto* current = Device::GetCurrentDevice()) {
            model_device_ = ProcessDeviceSelection{current->GetType(), current->GetDeviceId()};
        }
    }
    spdlog::info("TestExecutor: External model set");
}

bool TestExecutor::BuildModelFromConfig() {
    if (model_) {
        spdlog::info("TestExecutor: Using pre-set model");
        return true;
    }

    spdlog::info(
        "TestExecutor: Building model from {} layer configs through ModelBuilder",
        config_.layers.size());
    BuiltModel built = BuildSequentialFromConfig(config_);
    if (!built.ok()) {
        spdlog::error(
            "TestExecutor: ModelBuilder rejected test model: {}",
            built.error_message.empty() ? "unknown model construction failure"
                                        : built.error_message);
        return false;
    }

    model_ = std::make_shared<SequentialExecutableModel>(std::move(built.model));
    RouteSequenceLengths(*model_, config_);
    GiveNodeEnds(*model_, config_);
    return true;
}

bool TestExecutor::Initialize(int /*batch_size*/) {
    std::string target_transform_error;
    if (!ResolveRunTargetTransform(config_.regression_target_transform, config_.output_size,
                                   target_transform_error)) {
        spdlog::error(
            "TestExecutor: regression target transform is invalid: {}",
            target_transform_error);
        return false;
    }
    if (config_.regression_target_transform.enabled) {
        spdlog::info(
            "TestExecutor: resolved StandardScaler regression target state "
            "'{}' for {} outputs; loss is transformed-space and MAE/RMSE "
            "are original-unit metrics",
            config_.regression_target_transform.state_path,
            config_.regression_target_transform.scales.size());
    }

    // Build model from configuration if not already set
    if (!BuildModelFromConfig()) {
        spdlog::error("TestExecutor: Failed to build model from config");
        return false;
    }

    // The loss the run trained with: the trained run's settings (manual
    // class weights are the loss node's own, owner Q-c1) and its policy's
    // balanced weights, so Run Test's loss is the run's test loss (L2).
    try {
        loss_ = BuildLossFromConfig(trained_ ? trained_->config : config_, labels_.get());
        // Every loss of the graph, the first being loss_ (TOFIX251 251.15),
        // over this test's run (its resolved target transform): the trained
        // run's losses are the same (TrainedGraphChange).
        objective_ = std::make_unique<RunObjective>(config_, *loss_, labels_.get());
    } catch (const std::exception& e) {
        spdlog::error(
            "TestExecutor: failed to build configured loss: {}", e.what());
        return false;
    }

    const bool regression_mode = UsesContinuousTargetMetrics(config_);
    UpdateMetrics([regression_mode](TestingMetrics& m) {
        m.regression_mode = regression_mode;
    });

    // Classification-only detail structures. Continuous targets use
    // MAE/RMSE across every output value instead of class decisions.
    if (regression_mode || MeasuredInsteadOfAccuracy(RunMeasureOf(config_)) ||
        config_.sequence_batch.create_causal_lm_targets) {
        return true;
    }

    // Initialize confusion matrix
    int num_classes = UsesScalarBinaryTargets(config_.loss_type)
        ? 2
        : static_cast<int>(config_.output_size);
    UpdateMetrics([num_classes](TestingMetrics& m) {
        m.confusion_matrix.Resize(num_classes);
        m.per_class_metrics.resize(num_classes);
        for (int i = 0; i < num_classes; ++i) {
            m.per_class_metrics[i].class_id = i;
            m.per_class_metrics[i].class_name = "Class " + std::to_string(i);
        }
    });

    // The label's classes (a text label column's, a dataset's folders) name
    // the results (TOFIX145).
    if (!class_names_.empty()) {
        UpdateMetrics([this](TestingMetrics& m) {
            m.confusion_matrix.class_names = class_names_;
            for (size_t i = 0; i < m.per_class_metrics.size() && i < class_names_.size(); ++i) {
                m.per_class_metrics[i].class_name = class_names_[i];
            }
        });
    }

    return true;
}

void TestExecutor::Test(
    int batch_size,
    TestBatchCallback batch_cb,
    TestCompleteCallback complete_cb)
{
    if (is_testing_.exchange(true)) {
        spdlog::warn("TestExecutor: Already testing");
        return;
    }
    stop_requested_.store(false);
    UpdateMetrics([](TestingMetrics& m) {
        m = TestingMetrics{};
        m.is_testing = true;
        m.status_message = "Activating model device for testing";
    });
    try {
        // All test modalities share this boundary. Activate the recorded owner
        // BEFORE batch tensors, loss construction or the first model forward.
        // Binding execution metadata alone does not switch ArrayFire's backend.
        ScopedActiveExecutionDeviceContext active;
        auto owner = model_device_;
        if (!model_) owner = Device::GetProcessDevice();
        if (model_ && !owner) {
            throw std::runtime_error(
                "Run Test has no model device ownership. Reload the checkpoint "
                "through Train > Test > Load Checkpoint for Testing.");
        }
        if (owner) {
            const auto activation = Device(owner->type, owner->device_id).ActivateExact(false);
            if (!activation.success) {
                throw std::runtime_error(fmt::format(
                    "Run Test could not activate the model device (type={}, id={}): {}. "
                    "No fallback was attempted. Make that device available or reload "
                    "the checkpoint on an available device before testing.",
                    static_cast<int>(owner->type), owner->device_id, activation.message));
            }
        }
        // The policy a training run resolves too (the session's execution policy,
        // else the graph's): a test after a Strict training run is Strict.
        const auto policy = ResolveRunExecutionPolicy(config_.strict_execution, "TestExecutor");
        const auto context = CaptureCurrentExecutionDeviceContext(policy);
        if (!context.valid) {
            throw std::runtime_error("Run Test execution context is invalid: " + context.error);
        }
        RecordRunExecutionDeviceBind(context, std::string(), "TestExecutor");
        if (!model_) {
            if (const auto* current = Device::GetCurrentDevice()) {
                model_device_ = ProcessDeviceSelection{current->GetType(), current->GetDeviceId()};
            }
        }
        ScopedExecutionDeviceContext binding(context);
        // As in training: under Strict a provider failure stops the test
        // instead of changing its route (TOFIX232).
        const ScopedNeuralDispatchObserver provider_observer(&RecordNeuralDispatchForActiveTrace);
        const ScopedNeuralProviderFailurePolicy provider_policy(
            IsStrictExecutionPolicy(policy) ? NeuralProviderFailurePolicy::Fail
                                            : NeuralProviderFailurePolicy::FallBack);
        spdlog::info(
            "TestExecutor: model device activated; owner={}:{} effective={}:{} "
            "device='{}' execution_policy={} selection_fallback=false",
            context.requested_backend, context.requested_device_id,
            context.effective_backend, context.effective_device_id,
            context.device_name, context.ExecutionPolicyName());
        TestImpl(batch_size, batch_cb, complete_cb);
    } catch (const std::exception& e) {
        is_testing_.store(false);
        UpdateMetrics([&](TestingMetrics& m) {
            m.is_testing = false;
            m.is_complete = false;
            m.status_message = std::string("Testing failed: ") + e.what();
        });
        throw;
    }
}

void TestExecutor::TestImpl(int batch_size, TestBatchCallback batch_cb,
                            TestCompleteCallback complete_cb) {
    if (!test_role_) throw std::runtime_error("TestExecutor has no test dataset");
    // The graph the model trained with (owner Q16): another loss, output
    // width or target form would score other targets than it learnt.
    if (trained_) {
        const std::string changed = TrainedGraphChange(trained_->config, config_);
        if (!changed.empty())
            throw std::runtime_error("the graph changed since training (" + changed +
                                     "); train again or load the matching checkpoint");
    }
    // The run's test role, built here on the testing thread as a training
    // run builds its batchers (TOFIX242 2.3e); it may finish the
    // configuration (input size, audio features) before the model is read.
    // A Stop while it prepares the data (an audio set's first preparation)
    // ends the test as stopped, not failed.
    TestRoleBatcher role;
    try {
        role = test_role_(config_, batch_size, trained_ ? &*trained_ : nullptr, [this] { return ShouldStop(); });
    } catch (const std::exception&) {
        if (!ShouldStop()) throw;
        UpdateMetrics([](TestingMetrics& m) {
            m.is_testing = false;
            m.is_complete = false;
            m.status_message = "Testing stopped while the data was being prepared";
        });
        is_testing_.store(false);
        spdlog::info("TestExecutor: stopped while the data was being prepared");
        if (complete_cb) complete_cb(GetMetrics());
        return;
    }
    // The model knows a table's columns by their place. A run that kept no
    // names, and rows that give none (sparse features), are tested as before;
    // pins with names keep their own (part_reader.h).
    if (role.rows && !config_.HasFields()) {
        const auto& names = TrainedFeatureNames(trained_ ? trained_->config : config_);
        const auto given = names.empty() ? std::vector<std::string>{} : role.rows->FeatureColumnNames();
        if (!given.empty()) CheckTableFeatureOrder(names, given, role.source_dataset.empty() ? "Test" : "Test table '" + role.source_dataset + "'");
    }
    row_file_ = role.row_file;
    labels_ = TestLabels(role);
    class_names_ = !role.class_names.empty() ? role.class_names
                   : labels_                 ? labels_->classes
                                             : std::vector<std::string>{};
    if (role.sequences) {
        TestCausalSequence(std::move(role), batch_size, batch_cb, complete_cb);
        return;
    }
    if (config_.sequence_batch.enabled) {
        throw std::runtime_error("Sequence Run Test needs the graph's token windows; this dataset has none.");
    }

    // Initialize
    if (!Initialize(batch_size)) {
        const std::string detail =
            "TestExecutor could not initialize the model or "
            "configured loss";
        UpdateMetrics([&detail](TestingMetrics& m) {
            m.is_testing = false;
            m.is_complete = false;
            m.status_message = "Testing failed: " + detail;
        });
        spdlog::error("TestExecutor: {}", detail);
        is_testing_.store(false);
        throw std::runtime_error(detail);
    }

    // Setup metrics
    // A time-to-event model is scored by its C-index, a noise removal model by
    // its SI-SDR gain, a model tested on classes it has no output for by its
    // equal error rate and a model that compares pairs by its mean recall, never
    // by its class outputs.
    const std::shared_ptr<const RunMeasure> measure = RunMeasureOf(config_);
    const bool time_to_event = UsesTimeToEventTargets(config_);
    const bool regression_mode = UsesContinuousTargetMetrics(config_);
    const bool value_mode = regression_mode || MeasuredInsteadOfAccuracy(measure);
    const std::string& source_dataset = role.source_dataset;
    const std::vector<size_t> kept_shape = UsesSpatialSequentialInput(config_) ? config_.input_shape : std::vector<size_t>{};
    const bool classifier_decision = !config_.decision.Empty() && !value_mode && config_.metric_sampling == MetricSampling::None;
    const std::string applied = classifier_decision ? DescribeModelDecision(config_.decision, {}) : std::string();
    const bool calibrated = classifier_decision && config_.decision.calibration != ModelDecision::Calibration::None;
    UpdateMetrics([regression_mode, time_to_event, &measure, &source_dataset, &kept_shape, &applied,
                   calibrated](TestingMetrics& m) {
        m.time_to_event_mode = time_to_event;
        m.measure = measure;
        m.test_measure = {};
        m.current_batch = 0;
        m.total_batches = 0;
        m.total_samples = 0;
        m.correct_predictions = 0;
        m.test_loss = 0.0f;
        m.loss_parts.clear();
        m.loss_parts_note.clear();
        m.test_accuracy = 0.0f;
        m.regression_mode = regression_mode;
        m.test_mae = 0.0f;
        m.test_rmse = 0.0f;
        m.total_target_values = 0;
        m.is_testing = true;
        m.is_complete = false;
        m.status_message = "Starting testing...";
        m.predictions.clear();
        m.ground_truth.clear();
        m.confidences.clear();
        m.regression_truth.clear();
        m.regression_predictions.clear();
        m.regression_width = 0;
        m.regression_note.clear();
        m.row_errors.clear();
        m.rows_note.clear();
        m.row_ids.clear();
        m.row_files.clear();
        m.risks.clear();
        m.source_dataset = source_dataset;
        m.class_probabilities.clear();
        m.probability_classes = 0;
        m.pair_metrics.reset();
        m.retrieval_metrics.reset();
        m.pair_scores.reset();
        m.roc.reset();
        m.pr.reset();
        m.curves_note.clear();
        m.kept_inputs.clear();
        m.kept_input_bytes = 0;
        m.kept_input_shape = kept_shape;
        m.layer_features.clear();
        m.layer_features_note.clear();
        m.decision_applied = applied;
        m.decision_calibrated = calibrated;
    });
    dropped_feature_layers_.clear();
    feature_layer_of_module_.clear();

    IBatcher* rows = role.rows.get();
    const size_t total_batches = rows ? rows->GetNumBatches() : 0;
    UpdateMetrics([total_batches, this](TestingMetrics& m) {
        m.total_batches = static_cast<int>(total_batches);
        m.batch_limit = batch_limit_;
    });

    spdlog::info("TestExecutor: Starting testing with batch_size={}, {} batches", batch_size, total_batches);

    if (total_batches == 0) {
        const std::string message =
            "Testing has no test batches. Check that the trained dataset has a "
            "non-empty test split and that Train > Test uses the same effective "
            "dataset/materialized dataset that training used.";
        UpdateMetrics([&message](TestingMetrics& m) {
            m.is_testing = false;
            m.is_complete = false;
            m.status_message = message;
        });
        is_testing_.store(false);
        spdlog::error("TestExecutor: {}", message);
        throw std::runtime_error(message);
    }

    // Set model to evaluation mode (disables dropout, etc.)
    model_->SetTraining(false);
    // Sparse rows reach a model with a sparse first projection as CSR, as in training.
    rows->SetSparseFeatureOutput(model_->SupportsSparseCsrInput());

    auto start_time = std::chrono::steady_clock::now();

    if (config_.metric_sampling != MetricSampling::None) {
        TestMetricLearning(*rows, batch_size);
    } else if (MeasuresHeldOutClasses(measure)) {
        // The Test classes are not in Train: the model has no output for them.
        // They are compared by the measure alone.
        TestRowMetrics(*rows, batch_size, batch_cb);
        const ClassWords words = ClassWordsFor(OverRecordings(config_));
        UpdateMetrics([&words](TestingMetrics& m) {
            m.test_loss = std::numeric_limits<float>::quiet_NaN();
            m.rows_note = std::string("The Test ") + words.many +
                          " are not in Train: the model does not name them, so there is no loss, no accuracy and no "
                          "result for each row.";
        });
    } else {
        // The run's evaluation (training_pass.h): forward, the loss with its
        // weight and the metrics summed on the device; the sums read on the
        // report cadence for the progress shown, and at the end.
        // Every loss's sums (TOFIX251 251.15): the test loss is their total,
        // accuracy, MAE and RMSE the first loss's (`metrics`).
        ObjectivePass pass(*objective_, kNoTagLabels, false);
        PassMetrics& metrics = pass.First();
        TrainingPassBatches batches(*rows, config_);
        batches.Reset();
        TrainingStepInput step;
        const int total = static_cast<int>(total_batches);
        int batch_num = 0;
        bool read_last = false;
        float running_accuracy = 0.0f;
        const auto read_sums = [&]() {
            pass.Read("TestExecutor::ReadTestLoss", "TestExecutor::ReadTestAccuracy");
        };
        while (!batches.Complete()) {
            if (ShouldStop()) break;
            if (batch_limit_ > 0 && batch_num >= batch_limit_) {
                UpdateMetrics([](TestingMetrics& m) { m.partial = true; });
                spdlog::info("TestExecutor: quick test stopped after {} batches", batch_num);
                break;
            }
            if (!batches.Next(step)) break;
            ++batch_num;

            // The observer comes off the shared model even when the forward
            // pass throws.
            WatchLayerFeatures(true);
            struct StopWatching {
                TestExecutor* executor;
                ~StopWatching() { executor->WatchLayerFeatures(false); }
            } stop_watching{this};
            const Tensor predictions = EvaluateStep(*model_, config_, batches, step, pass);
            KeepRowResults(step, predictions);

            const bool report = ReportsTestBatch(config_, batch_num, total, step.last);
            read_last = report;
            std::optional<float> running_loss;
            if (report) {
                read_sums();
                if (!value_mode) running_accuracy = metrics.Accuracy();
                running_loss = pass.Total();
            }
            UpdateMetrics([&](TestingMetrics& m) {
                m.current_batch = batch_num;
                if (running_loss) m.test_loss = *running_loss;
                if (!value_mode) m.test_accuracy = running_accuracy;
                m.status_message = "Testing batch " + std::to_string(batch_num) + "...";
            });
            if (batch_cb) batch_cb(batch_num, total, running_accuracy);
        }
        if (batch_num > 0) {
            if (!read_last) read_sums();
            if (const std::string non_finite = pass.NonFiniteWords("the test loss"); !non_finite.empty()) {
                spdlog::warn("TestExecutor: {} (NaN / infinite values in the test data, or a diverged model)",
                             non_finite);
            }
            const float loss = pass.Total();
            // Each loss of a graph with several, and what the single figures are.
            std::vector<TestLossPart> parts;
            std::string parts_note;
            if (pass.Count() > 1) {
                for (size_t i = 0; i < pass.Count(); ++i)
                    parts.push_back({objective_->At(i).label, objective_->At(i).weight, pass.Loss(i)});
                parts_note = "The loss is the total of the graph's " + std::to_string(pass.Count()) +
                             " losses, each times its weight" +
                             (metrics.Sound() || metrics.Pairs() ? "."
                                              : "; accuracy, MAE, RMSE and the per-row results are the first loss's ('" +
                                                    objective_->At(0).label + "').");
            }
            const float accuracy = metrics.Accuracy();
            const float mae = metrics.Mae();
            const float rmse = metrics.Rmse();
            const uint64_t values = metrics.totals.regression_values;
            // The C-index's own rows are kept too; any other measure is its value.
            std::optional<PassConcordance> concordance;
            std::optional<RunMeasureValue> measured;
            if (metrics.TimeToEvent()) {
                concordance = ReadPassConcordance(metrics, config_, batches.Batcher(), "TestExecutor::ReadTestConcordance",
                                                  "the test rows");
                measured = MeasureValueOf(*concordance);
            } else {
                measured = ReadPassMeasure(pass, config_, batches.Batcher(), "TestExecutor::ReadTestMeasure",
                                           "the test rows");
                if (measured) AddLearnedFigures(*model_, config_, *measured);
            }
            UpdateMetrics([&](TestingMetrics& m) {
                m.test_loss = loss;
                m.loss_parts = parts;
                m.loss_parts_note = parts_note;
                if (measured) m.test_measure = std::move(*measured);
                if (concordance) {
                    m.test_c_index_strata = std::move(concordance->result.strata);
                    m.test_events = concordance->result.events;
                    m.batches_without_event = concordance->batches_without_event;
                    // The rows the C-index read, in its order (the same batches as row_ids).
                    if (concordance->row_ids.size() == concordance->risks.size())
                        m.row_ids = std::move(concordance->row_ids);
                    m.risks = std::move(concordance->risks);
                } else if (regression_mode) {
                    m.test_mae = mae;
                    m.test_rmse = rmse;
                    m.total_target_values = static_cast<size_t>(values);
                } else if (IsAccuracy(accuracy)) {
                    m.test_accuracy = accuracy;
                }
            });
        }
        if ((config_.pair_metrics || config_.retrieval_metrics) && !ShouldStop()) TestRowMetrics(*rows, batch_size, {});
    }

    auto end_time = std::chrono::steady_clock::now();
    float total_time = std::chrono::duration<float>(end_time - start_time).count();

    // Compute final metrics: per class from the per-row confusion matrix.
    // Its accuracy is the decided classes' (the model's kept threshold or
    // calibration); without a kept decision the pass's own accuracy stands.
    if (!value_mode) {
        const bool keep_pass_accuracy = config_.decision.Empty() && config_.metric_sampling == MetricSampling::None;
        UpdateMetrics([keep_pass_accuracy](TestingMetrics& m) {
            const float pass_accuracy = m.test_accuracy;
            FinishClassifierMetrics(m);
            // No rows kept (rows_note): no confusion matrix to decide from.
            if (keep_pass_accuracy || !m.rows_note.empty()) m.test_accuracy = pass_accuracy;
        });
    }

    // Update final state
    UpdateMetrics([total_time](TestingMetrics& m) {
        m.total_time_seconds = total_time;
        m.samples_per_second = m.total_samples > 0 && total_time > 0.0f
            ? static_cast<float>(static_cast<double>(m.total_samples) / total_time) : 0.0f;
        m.is_testing = false;
        m.is_complete = true;
        m.status_message = "Testing complete";
    });

    // The testing thread is the only writer until it releases is_testing_.
    // Reading the log fields here avoids copying every prediction and layer.
    const auto& final_metrics = metrics_;
    spdlog::info("TestExecutor: Testing complete");
    if (std::isfinite(final_metrics.test_loss)) spdlog::info("  Loss: {:.4f}", final_metrics.test_loss);
    if (final_metrics.measure)
        spdlog::info("  {}: {}", final_metrics.measure->name, MeasureTestWords(*final_metrics.measure, final_metrics.test_measure));
    if (MeasuredInsteadOfAccuracy(final_metrics.measure)) {
        // No accuracy, MAE or RMSE.
    } else if (final_metrics.regression_mode) {
        spdlog::info("  MAE: {:.4f}", final_metrics.test_mae);
        spdlog::info("  RMSE: {:.4f}", final_metrics.test_rmse);
    } else {
        spdlog::info("  Accuracy: {:.2f}%",
                     final_metrics.test_accuracy * 100);
        spdlog::info("  Macro F1: {:.4f}", final_metrics.macro_f1);
    }
    spdlog::info("  Samples: {}", final_metrics.total_samples);
    spdlog::info("  Time: {:.2f}s ({:.0f} samples/sec)", total_time, final_metrics.samples_per_second);

    // Direct callers can start another test inside their callback. Preserve
    // an independent snapshot for them. TestManager consumes the result once.
    if (complete_cb) {
        const auto snapshot = GetMetrics();
        is_testing_.store(false);
        complete_cb(snapshot);
    } else {
        is_testing_.store(false);
    }
}

bool TestingMetrics::CheckLayerBudget(size_t layer, size_t samples, size_t width) {
    // Count floats, subtracting before multiplying, even for untrusted shapes.
    size_t remaining = kLayerFeatureBytes / sizeof(float);
    for (const auto& f : layer_features) {
        if (f.values.size() > remaining) {
            remaining = 0;
            break;
        }
        remaining -= f.values.size();
    }
    if (width != 0 && samples <= remaining / width) return true;
    layer_features_note += (layer_features_note.empty() ? "Too large to keep for the Projector: layer " : ", layer ") +
                           std::to_string(layer);
    const auto it = std::find_if(layer_features.begin(), layer_features.end(),
                                 [layer](const LayerFeatures& f) { return f.layer == layer; });
    if (it != layer_features.end()) layer_features.erase(it);
    return false;
}

void TestExecutor::WatchLayerFeatures(bool on) {
    SequentialModel* stack = model_ ? model_->AsSequentialModel() : nullptr;
    if (!stack || UsesContinuousTargetMetrics(config_)) return;
    if (!on) {
        stack->SetForwardObserver({});
        return;
    }
    if (feature_layer_of_module_.empty()) {
        // Each weight layer, and the activation right after it when there is one.
        static const char* const kActivations[] = {"ReLU", "LeakyReLU", "GELU", "Tanh", "Sigmoid", "ELU",
                                                   "SELU", "Swish", "Mish", "Softmax"};
        for (size_t i = 0; i < stack->Size(); ++i) {
            bool weights = false;
            for (const auto& [name, tensor] : stack->GetModule(i)->GetParameters())
                weights = weights || tensor.Shape().size() >= 2;
            if (!weights) continue;
            size_t recorded = i;
            if (i + 1 < stack->Size()) {
                const std::string next = stack->GetModule(i + 1)->GetName();
                for (const char* activation : kActivations)
                    if (next.rfind(activation, 0) == 0) recorded = i + 1;
            }
            feature_layer_of_module_[recorded] = i;
        }
    }
    stack->SetForwardObserver([this](size_t index, const Module&, const Tensor& output) {
        const auto found = feature_layer_of_module_.find(index);
        if (found == feature_layer_of_module_.end() || dropped_feature_layers_.count(found->second)) return;
        const auto& shape = output.Shape();
        af::array rows;  // [samples, width]
        if (shape.size() == 4) {
            rows = af::moddims(af::mean(af::mean(output.GetArrayRowMajor4D(), 0), 1),
                               static_cast<dim_t>(shape[2]), static_cast<dim_t>(shape[3])).T();
        } else if (shape.size() == 3) {
            rows = af::mean(output.GetArrayRowMajor3D(), 1);
            rows = af::moddims(rows, static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[2]));
        } else if (shape.size() == 2) {
            rows = output.GetSemanticArray();
        } else {
            return;
        }
        const size_t samples = static_cast<size_t>(rows.dims(0)), width = static_cast<size_t>(rows.dims(1));
        if (samples == 0 || width == 0) return;
        const size_t layer = found->second;
        // The test thread is the only appender. Check the budget before any
        // host transfer and keep device synchronization outside the metrics lock.
        bool keep = false;
        UpdateMetrics([&](TestingMetrics& m) { keep = m.CheckLayerBudget(layer, samples, width); });
        if (!keep) {
            dropped_feature_layers_.insert(layer);
            return;
        }
        // The Tensor owns the host read through the synchronous append.
        const Tensor features = Tensor::FromRowMajorFlatArray(af::flat(rows.T()).as(f32), {samples, width});
        const float* read = features.ReadData<float>();
        UpdateMetrics([&](TestingMetrics& m) {
            auto it = std::find_if(m.layer_features.begin(), m.layer_features.end(),
                                   [layer](const TestingMetrics::LayerFeatures& f) { return f.layer == layer; });
            if (it == m.layer_features.end()) {
                m.layer_features.push_back({layer, width, {}});
                it = std::prev(m.layer_features.end());
            }
            if (it->width != width) return;
            it->values.insert(it->values.end(), read, read + samples * width);
        });
    });
}

// Up to 20M floats (about 80 MB) per score, truth or prediction buffer.
bool TestingMetrics::CheckCurveBudget(size_t classes) {
    constexpr size_t kMaxCurveValues = 20'000'000;
    if (!curves_note.empty()) return false;
    if (class_probabilities.size() <= kMaxCurveValues &&
        classes <= kMaxCurveValues - class_probabilities.size()) return true;
    std::vector<float>().swap(class_probabilities);
    probability_classes = 0;
    curves_note = "ROC / PR skipped: the test set has too many scores to keep";
    return false;
}

void TestingMetrics::DiscardRegressionRows(const char* reason) {
    std::vector<float>().swap(regression_truth);
    std::vector<float>().swap(regression_predictions);
    // Rows that have an error of their own stay known by their numbers.
    if (row_errors.empty()) {
        std::vector<int64_t>().swap(row_ids);
        std::vector<std::string>().swap(row_files);
    }
    regression_width = 0;
    regression_note = reason;
}

bool TestingMetrics::CheckRegressionBudget(size_t rows, size_t width, const char* reason) {
    if (width == 0) throw std::invalid_argument("Run Test needs a positive regression output width");
    if (!regression_note.empty()) return false;
    if (regression_truth.size() <= kMaxRegressionValues &&
        rows <= (kMaxRegressionValues - regression_truth.size()) / width) return true;
    DiscardRegressionRows(reason);
    return false;
}

void TestExecutor::KeepAnsweredRows(const TrainingStepInput& step, const Tensor& predictions) {
    const Batch& batch = *step.batch;
    Tensor values;
    const Tensor& given = InTargetUnits(config_.loss_type, predictions, values);
    const size_t rows = batch.size, width = rows > 0 ? given.NumElements() / rows : 0;
    const Tensor of_rows = RowErrors(step, given);
    const float* error = of_rows.ReadData<float>();

    const bool whole = width <= TestingMetrics::kMaxKeptRowValues && given.Shape().size() == 2;
    bool keep = false;
    if (whole)
        UpdateMetrics([&](TestingMetrics& m) {
            keep = m.CheckRegressionBudget(rows, width, "The test set has too many values to keep: each row's error is kept, not its values.");
        });
    const float* truth = keep ? step.targets->ReadData<float>() : nullptr;
    const float* predicted = keep ? given.ReadData<float>() : nullptr;
    std::vector<std::string> files;
    const bool known = batch.row_ids.size() == rows;
    if (row_file_ && known)
        for (const int64_t row : batch.row_ids) files.push_back(row_file_(row));
    UpdateMetrics([&](TestingMetrics& m) {
        m.total_samples += static_cast<int64_t>(rows);
        if (known) m.row_ids.insert(m.row_ids.end(), batch.row_ids.begin(), batch.row_ids.end());
        m.row_files.insert(m.row_files.end(), std::make_move_iterator(files.begin()), std::make_move_iterator(files.end()));
        m.row_errors.insert(m.row_errors.end(), error, error + rows);
        if (!whole) m.regression_note = "The model gives " + std::to_string(width) + " values a row: each row's error is kept, not its values.";
        if (!keep) return;
        m.regression_width = static_cast<int>(width);
        m.regression_truth.insert(m.regression_truth.end(), truth, truth + rows * width);
        m.regression_predictions.insert(m.regression_predictions.end(), predicted, predicted + rows * width);
    });
}

void TestExecutor::KeepRowResults(const TrainingStepInput& step, const Tensor& predictions) {
    const Batch& batch = *step.batch;
    if (UsesContinuousTargetMetrics(config_) && batch.size > 0 && predictions.Shape() == step.targets->Shape() &&
        AnswersWithRows(config_, RunLosses(config_).front())) {
        KeepAnsweredRows(step, predictions);
        return;
    }
    // A graph that reads several inputs (TOFIX251 251.13, ruling Q6): the
    // pass's loss and accuracy only; its rows are counted, not kept.
    if (batch.HasFields()) {
        const char* note = UsesSoundTargets(config_)  ? kTestSoundsNotKept
                           : UsesPairTargets(config_) ? kTestPairsNotKept
                                                      : kTestRowsNotKept;
        UpdateMetrics([&batch, note](TestingMetrics& m) {
            m.total_samples += static_cast<int64_t>(batch.size);
            m.rows_note = note;
        });
        return;
    }
    const size_t output_width = config_.output_size;
    // The samples' dataset rows; a batch without them leaves row_ids shorter
    // than the samples, which readers take as "rows not known".
    const auto keep_row_ids = [this, &batch] {
        if (batch.row_ids.size() != batch.size) return;
        std::vector<std::string> files;
        if (row_file_) {
            files.reserve(batch.size);
            for (const int64_t row : batch.row_ids) files.push_back(row_file_(row));
        }
        UpdateMetrics([&batch, &files](TestingMetrics& m) {
            m.row_ids.insert(m.row_ids.end(), batch.row_ids.begin(), batch.row_ids.end());
            m.row_files.insert(m.row_files.end(), std::make_move_iterator(files.begin()),
                               std::make_move_iterator(files.end()));
        });
    };
    // A time-to-event model's rows are scored together (the C-index, read
    // at the pass's end); none is kept here.
    if (UsesTimeToEventTargets(config_)) {
        keep_row_ids();
        UpdateMetrics([&batch](TestingMetrics& m) { m.total_samples += static_cast<int64_t>(batch.size); });
        return;
    }
    if (UsesContinuousTargetMetrics(config_)) {
        // MAE / RMSE are the pass's device sums; the rows are read only
        // while the per-row table keeps them.
        bool keep = false;
        UpdateMetrics([&](TestingMetrics& m) {
            m.total_samples += static_cast<int64_t>(batch.size);
            keep = m.CheckRegressionBudget(batch.size, output_width);
        });
        if (!keep) return;
        const size_t value_count = batch.size * output_width;
        const float* pred_data = predictions.Data<float>();
        const float* target_data = batch.labels.Data<float>();
        UpdateMetrics([&](TestingMetrics& m) {
            // In the target's own units, like MAE / RMSE: a scaled target
            // (StandardScaler) is scaled back.
            const RegressionTargetTransform& transform = config_.regression_target_transform;
            m.regression_width = static_cast<int>(output_width);
            for (size_t i = 0; i < value_count; ++i) {
                const double truth = transform.InverseValue(target_data[i], i % output_width);
                const double predicted = transform.InverseValue(pred_data[i], i % output_width);
                constexpr double limit = (std::numeric_limits<float>::max)();
                if (!(std::abs(truth) <= limit && std::abs(predicted) <= limit)) {
                    m.DiscardRegressionRows("Per-row results skipped because a value in the original units is "
                                            "not finite or exceeds the Float32 range");
                    keep = false;
                    return;
                }
                m.regression_truth.push_back(static_cast<float>(truth));
                m.regression_predictions.push_back(static_cast<float>(predicted));
            }
        });
        if (keep) keep_row_ids();
        return;
    }

    keep_row_ids();
    // The per-row table, confusion matrix and curves read the batch's output
    // and labels (the pass's loss and accuracy do not).
    const float* pred_data = predictions.Data<float>();
    // Class-index targets (int32 [N]: Cross Entropy, NLL, Focal, role_transform.h)
    // or a row per sample (one-hot [N, K], a binary 0 / 1).
    const bool class_indices = batch.labels.GetDataType() == DataType::Int32;
    const int32_t* target_classes = class_indices ? batch.labels.ReadData<int32_t>() : nullptr;
    const float* target_data = class_indices ? nullptr : batch.labels.Data<float>();

    const auto decision_mode =
        ClassificationDecisionModeForLoss(config_.loss_type);
    const auto score_form = ModelPredictionForm(config_);
    std::vector<float> probabilities;
    probabilities.reserve(std::max<size_t>(output_width, 2));

    // Inputs Explain can use: not token ids (an Embedding's input).
    const bool token_ids = !config_.layers.empty() && (config_.layers.front().type == gui::NodeType::Embedding ||
                                                       config_.layers.front().type == gui::NodeType::Concatenate);
    const bool keep_inputs = !token_ids && batch.size > 0 && batch.data.NumElements() > 0 &&
                             batch.data.NumElements() % batch.size == 0;
    const size_t sample_width = batch.size > 0 ? batch.data.NumElements() / batch.size : 0;
    const float* input_data = nullptr;  // read from the device once, when a sample is kept

    for (size_t b = 0; b < batch.size; ++b) {
        const float* sample_pred = pred_data + b * output_width;
        int pred_class = ClassificationPredictedClass(
            sample_pred, output_width, decision_mode);

        // Get ground truth (the class index, or argmax of a one-hot row)
        int true_class = class_indices
            ? static_cast<int>(target_classes[b])
            : ClassificationTargetClass(target_data + b * output_width, output_width, decision_mode);

        // Curves, thresholds and confidence all refer to the same distribution.
        probabilities.clear();
        const size_t classes = ClassificationClassProbabilities(
            sample_pred, output_width, decision_mode, probabilities, score_form);
        if (!config_.decision.Empty() && classes >= 2)
            pred_class = ApplyModelDecision(config_.decision, probabilities);
        const float confidence = probabilities.at(static_cast<size_t>(pred_class));

        // Update metrics
        UpdateMetrics([&, pred_class, true_class, confidence, classes](TestingMetrics& m) {
            if (m.CheckCurveBudget(classes)) {
                m.probability_classes = static_cast<int>(classes);
                m.class_probabilities.insert(m.class_probabilities.end(), probabilities.begin(),
                                             probabilities.end());
            }
            // An index into the kept per-sample lists: int (a sample past
            // INT_MAX is counted but not kept)
            const int64_t sample = m.total_samples;
            if (keep_inputs && sample <= std::numeric_limits<int>::max() &&
                (pred_class != true_class || sample < TestingMetrics::kKeptFirstSamples) &&
                m.kept_input_bytes <= TestingMetrics::kKeptInputBytes &&
                sample_width <= (TestingMetrics::kKeptInputBytes - m.kept_input_bytes) / sizeof(float)) {
                if (!input_data) input_data = batch.data.ReadData<float>();
                if (input_data) {
                    const float* row = input_data + b * sample_width;
                    m.kept_inputs.push_back({static_cast<int>(sample), std::vector<float>(row, row + sample_width)});
                    m.kept_input_bytes += sample_width * sizeof(float);
                }
            }
            m.total_samples++;
            if (pred_class == true_class) {
                m.correct_predictions++;
            }
            m.predictions.push_back(pred_class);
            m.ground_truth.push_back(true_class);
            m.confidences.push_back(confidence);
            m.confusion_matrix.Add(true_class, pred_class);
        });
    }
}

MetricEvaluation TestExecutor::EvaluateTestRows(IBatcher& rows, int batch_size, bool nearest_neighbours,
                                                const TestBatchCallback& batch_cb) {
    MetricEvaluationSpec spec = MetricEvaluationSpecFor(config_);
    spec.nearest_neighbours = nearest_neighbours;
    spec.score_bins = kPairScoreSteps;
    if (batch_limit_ > 0) {
        spec.max_rows = std::min(spec.max_rows, static_cast<size_t>(batch_limit_) * static_cast<size_t>(batch_size));
    }
    const int total = metrics_.total_batches;
    int batch_num = 0;
    return EvaluateMetricLearning(
        rows,
        [&](const Batch& batch) {
            Tensor embeddings = ForwardEmbeddings(*model_, config_, batch);
            if (batch_cb) {
                ++batch_num;
                UpdateMetrics([batch_num](TestingMetrics& m) {
                    m.current_batch = batch_num;
                    m.status_message = "Testing batch " + std::to_string(batch_num) + "...";
                });
                batch_cb(batch_num, total, 0.0f);
            }
            return embeddings;
        },
        spec, [this] { return ShouldStop(); });
}

void TestExecutor::KeepRowMetrics(const MetricEvaluation& evaluation, TestingMetrics& m) const {
    m.pair_metrics = evaluation.pair;
    m.retrieval_metrics = evaluation.retrieval;
    m.pair_scores = PairScoresOf(evaluation, config_);
    if (m.measure && m.measure->key == kEqualErrorRateKey) m.test_measure = MeasureValueOf(evaluation, config_);
    // A whole test compares the rows it can; a quick one says it is quick.
    m.partial = m.partial || (evaluation.truncated && (batch_limit_ > 0 || m.metric_learning_mode));
}

void TestExecutor::TestRowMetrics(IBatcher& rows, int batch_size, const TestBatchCallback& batch_cb) {
    const MetricEvaluation evaluation = EvaluateTestRows(rows, batch_size, /*nearest_neighbours=*/false, batch_cb);
    UpdateMetrics([&](TestingMetrics& m) {
        KeepRowMetrics(evaluation, m);
        if (MeasuresHeldOutClasses(m.measure)) m.total_samples = static_cast<int64_t>(evaluation.rows);
    });
    spdlog::info("TestExecutor: {}", DescribeMetricEvaluation(evaluation));
}

void TestExecutor::TestMetricLearning(IBatcher& rows, int batch_size) {
    // The loss over the builder's pairs / triplets, as training evaluates it
    // (training_pass.h): weighted by each batch's pairs / triplets, summed on
    // the device and read once; the run's total, its loss times the loss
    // node's Weight.
    MetricBatchSampler sampler(rows, config_.metric_sampling, config_.metric_mining,
                               static_cast<uint64_t>(std::max(config_.dataloader_seed, 0)));
    ObjectivePass pass(*objective_, kNoTagLabels, false);
    TrainingPassBatches batches(sampler);
    batches.Reset();
    TrainingStepInput step;
    int loss_batches = 0;
    while (!ShouldStop() && !batches.Complete()) {
        if (batch_limit_ > 0 && loss_batches >= batch_limit_) break;
        if (!batches.Next(step)) break;
        EvaluateStep(*model_, config_, batches, step, pass);
        ++loss_batches;
    }
    float test_loss = 0.0f;
    if (loss_batches > 0) {
        pass.Read("TestExecutor::ReadMetricLearningLoss", "TestExecutor::ReadMetricLearningCounts");
        test_loss = pass.Total();
    }

    // 1-NN classification + the Pair / Retrieval Metrics over the plain rows.
    const MetricEvaluation evaluation = EvaluateTestRows(rows, batch_size, /*nearest_neighbours=*/true, {});
    int64_t max_class = 0;
    for (int64_t id : evaluation.class_ids) max_class = std::max(max_class, id);
    const int num_classes = static_cast<int>(max_class) + 1;

    UpdateMetrics([&](TestingMetrics& m) {
        m.metric_learning_mode = true;
        KeepRowMetrics(evaluation, m);
        m.test_loss = test_loss;
        m.current_batch = loss_batches;
        m.confusion_matrix.Resize(num_classes);
        m.per_class_metrics.assign(static_cast<size_t>(num_classes), ClassMetrics{});
        for (int i = 0; i < num_classes; ++i) {
            m.per_class_metrics[static_cast<size_t>(i)].class_id = i;
            m.per_class_metrics[static_cast<size_t>(i)].class_name =
                static_cast<size_t>(i) < class_names_.size()
                    ? class_names_[static_cast<size_t>(i)]
                    : "Class " + std::to_string(i);
        }
        for (size_t i = 0; i < evaluation.nearest_classes.size(); ++i) {
            const int truth = static_cast<int>(evaluation.class_ids[i]);
            const int predicted = static_cast<int>(evaluation.nearest_classes[i]);
            m.total_samples++;
            if (predicted == truth) m.correct_predictions++;
            m.predictions.push_back(predicted);
            m.ground_truth.push_back(truth);
            m.confidences.push_back(1.0f);
            m.confusion_matrix.Add(truth, predicted);
        }
    });
    spdlog::info("TestExecutor: metric-learning test: 1-NN accuracy over {} rows; {}",
                 evaluation.nearest_classes.size(), DescribeMetricEvaluation(evaluation));
}

void TestExecutor::Stop() {
    stop_requested_.store(true);
}

TestingMetrics TestExecutor::GetMetrics() const {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return metrics_;
}

TestingMetrics TestExecutor::TakeMetrics() {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    return std::move(metrics_);
}

void TestExecutor::UpdateMetrics(const std::function<void(TestingMetrics&)>& updater) {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    updater(metrics_);
}

} // namespace cyxwiz
