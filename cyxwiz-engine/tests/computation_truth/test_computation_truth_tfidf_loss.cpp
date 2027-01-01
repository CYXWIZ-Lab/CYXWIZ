#include "../oracle/oracle_test.h"
#include "../../src/core/execution_device_context.h"
#include "../../src/core/materialization_memory_guard.h"
#include "../../src/core/metric_learning_metrics.h"
#include "../../src/core/node_executors/tfidf_vectorizer_operator.h"
#include <cyxwiz/activation.h>
#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/layers/dense.h>
#include <cyxwiz/layers/linear.h>
#include <cyxwiz/loss.h>
#include <cyxwiz/losses/metric_learning.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/adaptive.h>
#include <cyxwiz/optimizers/lamb.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include <cyxwiz/training_trace.h>

#include "algorithms/arrayfire_backend_utils.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

thread_local std::vector<cyxwiz::ArrayFireHostSyncEvent>* g_host_sync_events =
    nullptr;

void RecordHostSyncEvent(const cyxwiz::ArrayFireHostSyncEvent& event) {
    if (g_host_sync_events != nullptr) {
        g_host_sync_events->push_back(event);
    }
}

bool IsClassValidationScalar(const cyxwiz::ArrayFireHostSyncEvent& event) {
    return event.selected_backend == "opencl" && event.attribution_category == "loss_input_validation" &&
           event.attribution_operation == "CrossEntropy" && event.reason_code == "class_index_validation" &&
           event.tensor_layout == "scalar" && event.tensor_dtype == "float32" && event.bytes == sizeof(float);
}

bool IsDeclaredMetricReadback(
    const cyxwiz::ArrayFireHostSyncEvent& event) {
    if (event.attribution_category == "metric_input_validation") {
        return event.attribution_operation ==
                   "MetricLearning::PairDistance::LabelValidation" &&
               event.bytes == sizeof(uint32_t);
    }
    if (event.attribution_category != "metric_scalar_readback") {
        return false;
    }
    return (event.attribution_operation ==
                "MetricLearning::PairDistance" &&
            event.bytes == 5 * sizeof(float)) ||
           (event.attribution_operation ==
                "MetricLearning::Retrieval" &&
            event.bytes == 3 * sizeof(float));
}

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckNear(float actual, float expected, float tolerance,
               const std::string& message) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        Check(actual == expected,
              message + " encountered an unexpected non-finite value");
        return;
    }
    if (std::fabs(actual - expected) > tolerance) {
        std::ostringstream ss;
        ss << message << " expected=" << expected << " actual=" << actual
           << " tolerance=" << tolerance;
        Check(false, ss.str());
    }
}

struct Tolerance {
    float absolute = 0.0f;
    float relative = 0.0f;
};

Tolerance ReadTolerance(const json& test_case) {
    const auto& tolerance = test_case.at("tolerance");
    return {
        tolerance.at("atol").get<float>(),
        tolerance.at("rtol").get<float>(),
    };
}

void CheckNear(float actual, float expected, const Tolerance& tolerance,
               const std::string& message) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        Check(actual == expected,
              message + " encountered an unexpected non-finite value");
        return;
    }
    const float difference = std::fabs(actual - expected);
    const float allowed = tolerance.absolute +
        tolerance.relative * std::fabs(expected);
    if (difference > allowed) {
        std::ostringstream ss;
        ss << message << " expected=" << expected << " actual=" << actual
           << " absolute_error=" << difference
           << " allowed_error=" << allowed
           << " atol=" << tolerance.absolute
           << " rtol=" << tolerance.relative;
        Check(false, ss.str());
    }
}

std::vector<size_t> ReadShape(const json& tensor_fixture,
                              const std::string& context) {
    const auto shape = tensor_fixture.at("shape").get<std::vector<size_t>>();
    size_t element_count = 1;
    for (size_t dimension : shape) {
        Check(dimension == 0 ||
                  element_count <= std::numeric_limits<size_t>::max() / dimension,
              context + " shape product overflow");
        element_count *= dimension;
    }
    Check(tensor_fixture.at("values").size() == element_count,
          context + " value count does not match shape");
    return shape;
}

std::vector<float> ReadFloatValues(const json& tensor_fixture,
                                   const std::string& context) {
    ReadShape(tensor_fixture, context);
    return tensor_fixture.at("values").get<std::vector<float>>();
}

cyxwiz::Tensor FloatTensorFromFixture(const json& tensor_fixture,
                                      const std::string& context) {
    const auto values = ReadFloatValues(tensor_fixture, context);
    return cyxwiz::Tensor(ReadShape(tensor_fixture, context), values.data(),
                          cyxwiz::DataType::Float32);
}

std::vector<int64_t> ReadInt64Values(const json& tensor_fixture,
                                     const std::string& context) {
    ReadShape(tensor_fixture, context);
    return tensor_fixture.at("values").get<std::vector<int64_t>>();
}

cyxwiz::Tensor Int64TensorFromFixture(const json& tensor_fixture,
                                      const std::string& context) {
    const auto values = ReadInt64Values(tensor_fixture, context);
    return cyxwiz::Tensor(ReadShape(tensor_fixture, context), values.data(),
                          cyxwiz::DataType::Int64);
}

void CheckTensor(const cyxwiz::Tensor& actual,
                 const json& expected_fixture,
                 const Tolerance& tolerance,
                 const std::string& context) {
    const auto expected_shape = ReadShape(expected_fixture, context);
    Check(actual.Shape() == expected_shape, context + " shape mismatch");
    const auto expected = ReadFloatValues(expected_fixture, context);
    const cyxwiz::ScopedArrayFireHostSyncAttribution output_readback(
        cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump, context);
    const float* actual_values = actual.ReadData<float>();
    for (size_t i = 0; i < expected.size(); ++i) {
        CheckNear(actual_values[i], expected[i], tolerance,
                  context + "[" + std::to_string(i) + "]");
    }
}

json LoadTrainingCoreFixture(const fs::path& executable_path,
                             const char* explicit_path) {
    fs::path fixture_path;
    if (explicit_path && *explicit_path) {
        fixture_path = explicit_path;
    } else {
        fixture_path = fs::absolute(executable_path).parent_path() /
            "computation_truth_fixtures" /
            "training_core_pytorch.json";
    }

    std::ifstream stream(fixture_path);
    Check(stream.is_open(), "unable to open PyTorch fixture: " +
          fixture_path.string());

    json fixture;
    try {
        stream >> fixture;
    } catch (const std::exception& error) {
        Check(false, "unable to parse PyTorch fixture " +
              fixture_path.string() + ": " + error.what());
    }

    Check(fixture.value("schema_version", 0) == 1,
          "unsupported PyTorch fixture schema version");
    Check(fixture.at("oracle").value("name", "") == "PyTorch",
          "training-core fixture must declare PyTorch as its oracle");
    Check(fixture.at("oracle").value("device", "") == "cpu",
          "training-core fixture must be generated on PyTorch CPU");
    Check(!fixture.at("oracle").value("version", "").empty(),
          "training-core fixture must record the PyTorch version");
    Check(fixture.contains("cases") && fixture.at("cases").is_object(),
          "training-core fixture must contain cases");
    return fixture;
}

std::shared_ptr<arrow::Array> FinishStringArray(
    const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    for (const auto& value : values) {
        auto st = builder.Append(value);
        Check(st.ok(), st.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto st = builder.Finish(&array);
    Check(st.ok(), st.ToString());
    return array;
}

float ReadFloatValue(const std::shared_ptr<arrow::Table>& table,
                     const std::string& column_name,
                     int64_t row) {
    auto column = table->GetColumnByName(column_name);
    Check(column != nullptr, "missing float column " + column_name);
    Check(column->num_chunks() == 1, "expected one chunk for " + column_name);
    auto array = std::static_pointer_cast<arrow::FloatArray>(column->chunk(0));
    return array->Value(row);
}

int32_t ReadIntValue(const std::shared_ptr<arrow::Table>& table,
                     const std::string& column_name,
                     int64_t row) {
    auto column = table->GetColumnByName(column_name);
    Check(column != nullptr, "missing int column " + column_name);
    Check(column->num_chunks() == 1, "expected one chunk for " + column_name);
    auto array = std::static_pointer_cast<arrow::Int32Array>(column->chunk(0));
    return array->Value(row);
}

void TestMaterializationMemoryGuardThresholds() {
    const auto estimate = cyxwiz::EstimateDenseMaterializationMemory(
        10, 10, static_cast<uint64_t>(sizeof(float)));
    Check(estimate.raw_output_bytes == 400,
          "dense estimate should report raw float matrix bytes");
    Check(estimate.temporary_bytes == 800,
          "dense estimate should include conservative temporary bytes");
    Check(estimate.arrow_overhead_bytes == 50,
          "dense estimate should include Arrow overhead bytes");
    Check(estimate.estimated_peak_bytes == 1250,
          "dense estimate should report conservative peak bytes");

    cyxwiz::MaterializationMemorySnapshot snapshot;
    snapshot.detected = true;
    snapshot.available_bytes = 10000;
    auto decision = cyxwiz::EvaluateMaterializationMemory(estimate, snapshot);
    Check(decision.risk == cyxwiz::MaterializationMemoryRisk::Safe,
          "small estimate should be safe");
    Check(!decision.blocked, "safe estimate should not block");

    snapshot.available_bytes = 2000;
    decision = cyxwiz::EvaluateMaterializationMemory(estimate, snapshot);
    Check(decision.risk == cyxwiz::MaterializationMemoryRisk::Warning,
          "estimate above warning threshold should warn");
    Check(!decision.blocked, "warning estimate should not block");

    snapshot.available_bytes = 1600;
    decision = cyxwiz::EvaluateMaterializationMemory(estimate, snapshot);
    Check(decision.risk == cyxwiz::MaterializationMemoryRisk::Risky,
          "estimate above risky threshold should be risky");
    Check(!decision.blocked, "risky estimate is visible but not blocked yet");

    snapshot.available_bytes = 1300;
    decision = cyxwiz::EvaluateMaterializationMemory(estimate, snapshot);
    Check(decision.risk == cyxwiz::MaterializationMemoryRisk::Blocked,
          "estimate above blocked threshold should block");
    Check(decision.blocked, "blocked estimate should stop materialization");

    const auto overflow = cyxwiz::EstimateDenseMaterializationMemory(
        std::numeric_limits<uint64_t>::max(), 2, sizeof(float));
    Check(overflow.overflow, "overflowing estimate should be marked");
    decision = cyxwiz::EvaluateMaterializationMemory(overflow, snapshot);
    Check(decision.blocked, "overflowing estimate should block");

    cyxwiz::MaterializationMemoryPolicy hard_limit_policy;
    hard_limit_policy.hard_limit_bytes = 1000;
    snapshot.available_bytes = 10000;
    decision = cyxwiz::EvaluateMaterializationMemory(
        estimate, snapshot, hard_limit_policy);
    Check(decision.blocked,
          "configured hard limit should block independently of available RAM");
    Check(decision.reason.find("configured hard limit") != std::string::npos,
          "hard-limit decision should explain the configured limit");

    cyxwiz::MaterializationMemoryPolicy unknown_memory_policy;
    unknown_memory_policy.fallback_available_bytes = 0;
    snapshot = {};
    decision = cyxwiz::EvaluateMaterializationMemory(
        estimate, snapshot, unknown_memory_policy);
    Check(decision.blocked,
          "unknown memory without a conservative fallback should fail closed");
    Check(decision.reason.find("unknown") != std::string::npos,
          "unknown-memory decision should explain missing system memory");

    constexpr uint64_t kAcceptanceRows = 53043;
    const auto tfidf_5000 = cyxwiz::EstimateDenseMaterializationMemory(
        kAcceptanceRows, 5000, static_cast<uint64_t>(sizeof(float)));
    const auto tfidf_8000 = cyxwiz::EstimateDenseMaterializationMemory(
        kAcceptanceRows, 8000, static_cast<uint64_t>(sizeof(float)));
    Check(!tfidf_5000.overflow &&
              tfidf_5000.raw_output_bytes == 1060860000ULL &&
              tfidf_5000.estimated_peak_bytes == 3315187500ULL,
          "5,000-feature TF-IDF acceptance estimate should remain exact");
    Check(!tfidf_8000.overflow &&
              tfidf_8000.raw_output_bytes == 1697376000ULL &&
              tfidf_8000.estimated_peak_bytes == 5304300000ULL,
          "8,000-feature TF-IDF acceptance estimate should remain exact");
}

void TestTFIDFBlocksBeforeAllocationHeavyWork() {
    auto text = FinishStringArray({"alpha beta", "beta gamma"});
    auto input = arrow::Table::Make(
        arrow::schema({arrow::field("text", arrow::utf8())}), {text}, 2);

    cyxwiz::TFIDFVectorizerOperator op;
    std::string error;
    Check(op.Configure({
        {"text_col", "text"},
        {"max_features", "4"},
    }, error), error);

    cyxwiz::MaterializationMemoryContext memory_context;
    memory_context.policy.hard_limit_bytes = 1;
    memory_context.snapshot_override = cyxwiz::MaterializationMemorySnapshot{
        1024, 1024, true};
    op.SetMaterializationMemoryContext(memory_context);

    std::vector<cyxwiz::PipelineOperatorProgress> progress_events;
    op.SetProgressCallback(
        [&](const cyxwiz::PipelineOperatorProgress& event) {
            progress_events.push_back(event);
        });

    const auto result = op.Apply(input);
    Check(!result.ok(), "TF-IDF should reject a request above the hard limit");
    Check(result.status().IsCapacityError(),
          "blocked TF-IDF should return a structured capacity error");
    Check(progress_events.size() == 1,
          "blocked TF-IDF should stop after its preflight event");
    Check(progress_events.front().stage == "TF-IDF memory preflight",
          "blocked TF-IDF should identify the preflight stage");
    Check(progress_events.front().status == "blocked",
          "blocked TF-IDF should expose blocked status");
    Check(progress_events.front().memory_risk_level == "blocked",
          "blocked TF-IDF should expose blocked memory risk");
    Check(progress_events.front().message.find("configured hard limit") !=
              std::string::npos,
          "blocked TF-IDF should explain the configured hard limit");
}

void TestBoundedTFIDFMaterialization() {
    auto text = FinishStringArray({
        "apple banana apple",
        "banana carrot",
        "durian",
    });
    auto label = FinishStringArray({"pos", "neg", "pos"});

    auto schema = arrow::schema({
        arrow::field("text", arrow::utf8()),
        arrow::field("label", arrow::utf8()),
    });
    auto input = arrow::Table::Make(schema, {text, label}, 3);

    cyxwiz::TFIDFVectorizerOperator op;
    std::map<std::string, std::string> params = {
        {"text_col", "text"},
        {"label_col", "label"},
        {"max_features", "2"},
        {"use_idf", "true"},
        {"smooth_idf", "true"},
        {"norm", "none"},
    };

    std::vector<cyxwiz::PipelineOperatorProgress> progress_events;
    op.SetProgressCallback(
        [&](const cyxwiz::PipelineOperatorProgress& event) {
            progress_events.push_back(event);
        });

    std::string error;
    Check(op.Configure(params, error), error);
    auto result = op.Apply(input);
    Check(result.ok(), result.status().ToString());
    auto output = result.ValueOrDie();
    Check(!progress_events.empty(), "TF-IDF should emit materialization progress");
    Check(progress_events.front().stage == "TF-IDF memory preflight",
          "first TF-IDF progress event should be memory preflight");
    Check(progress_events.front().estimated_memory_bytes > 3 * 2 * sizeof(float),
          "preflight should report conservative peak memory, not raw bytes");
    Check(progress_events.front().message.find("risk=safe") != std::string::npos,
          "small TF-IDF preflight should report safe risk");
    Check(progress_events.front().memory_risk_level == "safe",
          "small TF-IDF preflight should expose structured safe risk");
    Check(progress_events.front().status == "running",
          "safe TF-IDF preflight should remain a running materialization event");
    Check(progress_events.front().message.find("Suggestion:") != std::string::npos,
          "TF-IDF preflight should include actionable suggestion");

    Check(output != nullptr, "TF-IDF output table is null");
    Check(output->num_rows() == 3, "TF-IDF output should preserve row count");
    Check(output->num_columns() == 3,
          "TF-IDF output should be max_features columns plus y");

    Check(output->GetColumnByName("tfidf_0") != nullptr,
          "missing tfidf_0");
    Check(output->GetColumnByName("tfidf_1") != nullptr,
          "missing tfidf_1");
    Check(output->GetColumnByName("tfidf_2") == nullptr,
          "bounded TF-IDF should not emit beyond max_features");

    const float idf_apple = std::log(4.0f / 2.0f) + 1.0f;
    const float idf_banana = std::log(4.0f / 3.0f) + 1.0f;
    CheckNear(ReadFloatValue(output, "tfidf_0", 0),
              2.0f * idf_apple,
              1e-5f,
              "row0 apple TF-IDF");
    CheckNear(ReadFloatValue(output, "tfidf_1", 0),
              idf_banana,
              1e-5f,
              "row0 banana TF-IDF");
    CheckNear(ReadFloatValue(output, "tfidf_0", 1), 0.0f, 1e-6f,
              "row1 apple TF-IDF");
    CheckNear(ReadFloatValue(output, "tfidf_1", 1),
              idf_banana,
              1e-5f,
              "row1 banana TF-IDF");
    CheckNear(ReadFloatValue(output, "tfidf_0", 2), 0.0f, 1e-6f,
              "row2 apple TF-IDF");
    CheckNear(ReadFloatValue(output, "tfidf_1", 2), 0.0f, 1e-6f,
              "row2 banana TF-IDF");

    Check(ReadIntValue(output, "y", 0) == 0, "first-seen label pos -> 0");
    Check(ReadIntValue(output, "y", 1) == 1, "second label neg -> 1");
    Check(ReadIntValue(output, "y", 2) == 0, "repeated label pos -> 0");
}

void TestTFIDFNGramMaterialization() {
    auto text = FinishStringArray({
        "not good",
        "not bad",
    });

    auto schema = arrow::schema({
        arrow::field("text", arrow::utf8()),
    });
    auto input = arrow::Table::Make(schema, {text}, 2);

    cyxwiz::TFIDFVectorizerOperator op;
    std::map<std::string, std::string> params = {
        {"text_col", "text"},
        {"max_features", "5"},
        {"use_idf", "false"},
        {"smooth_idf", "false"},
        {"norm", "none"},
        {"stop_words", "none"},
        {"ngram_range", "1,2"},
    };

    std::string error;
    Check(op.Configure(params, error), error);
    auto result = op.Apply(input);
    Check(result.ok(), result.status().ToString());
    auto output = result.ValueOrDie();
    Check(output != nullptr, "n-gram TF-IDF output table is null");
    Check(output->num_rows() == 2, "n-gram TF-IDF should preserve row count");
    Check(output->num_columns() == 5,
          "n-gram TF-IDF should emit unigram and bigram features");

    CheckNear(ReadFloatValue(output, "tfidf_0", 0), 0.0f, 1e-6f,
              "row0 bad unigram should be absent");
    CheckNear(ReadFloatValue(output, "tfidf_1", 0), 1.0f, 1e-6f,
              "row0 good unigram should be present");
    CheckNear(ReadFloatValue(output, "tfidf_2", 0), 1.0f, 1e-6f,
              "row0 not unigram should be present");
    CheckNear(ReadFloatValue(output, "tfidf_3", 0), 0.0f, 1e-6f,
              "row0 not bad bigram should be absent");
    CheckNear(ReadFloatValue(output, "tfidf_4", 0), 1.0f, 1e-6f,
              "row0 not good bigram should be present");
}

void TestCrossEntropyParity(const json& cases) {
    const auto& test_case = cases.at("cross_entropy_index_mean_f32");
    Check(test_case.value("operation", "") ==
              "torch.nn.functional.cross_entropy",
          "CrossEntropy fixture operation mismatch");
    Check(test_case.value("dtype", "") == "float32" &&
              test_case.value("target_dtype", "") == "int64",
          "CrossEntropy fixture dtype mismatch");
    Check(test_case.value("reduction", "") == "mean",
          "CrossEntropy fixture reduction mismatch");
    const auto logits = ReadFloatValues(test_case.at("logits"), "CE logits");
    const auto labels = ReadInt64Values(test_case.at("targets"), "CE targets");

    cyxwiz::Tensor predictions(
        ReadShape(test_case.at("logits"), "CE logits"), logits.data(),
        cyxwiz::DataType::Float32);
    cyxwiz::Tensor targets(
        ReadShape(test_case.at("targets"), "CE targets"), labels.data(),
        cyxwiz::DataType::Int64);
    cyxwiz::CrossEntropyLoss loss(cyxwiz::Reduction::Mean);
    cyxwiz::Tensor actual = loss.Forward(predictions, targets);

    const float expected = test_case.at("expected").at("loss").get<float>();
    const cyxwiz::ScopedArrayFireHostSyncAttribution output_readback(
        cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump,
        "CrossEntropy mean PyTorch parity");
    CheckNear(actual.ReadData<float>()[0], expected, ReadTolerance(test_case),
              "CrossEntropy mean PyTorch parity");
}

cyxwiz::Reduction ParseReduction(const std::string& reduction) {
    if (reduction == "none") {
        return cyxwiz::Reduction::None;
    }
    if (reduction == "mean") {
        return cyxwiz::Reduction::Mean;
    }
    Check(reduction == "sum", "unsupported CrossEntropy fixture reduction");
    return cyxwiz::Reduction::Sum;
}

void TestRegressionLossParity(const json& cases) {
    const auto& matrix = cases.at("regression_loss_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(),
          "regression loss matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32",
              name + " dtype mismatch");
        const auto prediction_values = ReadFloatValues(
            test_case.at("predictions"), name + " predictions");
        const auto target_values = ReadFloatValues(
            test_case.at("targets"), name + " targets");
        cyxwiz::Tensor predictions(
            ReadShape(test_case.at("predictions"), name + " predictions"),
            prediction_values.data(), cyxwiz::DataType::Float32);
        cyxwiz::Tensor targets(
            ReadShape(test_case.at("targets"), name + " targets"),
            target_values.data(), cyxwiz::DataType::Float32);
        predictions = cyxwiz::Tensor::FromSemanticArray(
            predictions.GetSemanticArray(), predictions.Shape());
        targets = cyxwiz::Tensor::FromSemanticArray(
            targets.GetSemanticArray(), targets.Shape());

        const auto reduction = ParseReduction(
            test_case.at("reduction").get<std::string>());
        const float parameter = test_case.at("parameter").get<float>();
        const std::string loss_type =
            test_case.at("loss_type").get<std::string>();
        std::unique_ptr<cyxwiz::Loss> loss;
        std::string expected_operation;
        if (loss_type == "mse") {
            loss = std::make_unique<cyxwiz::MSELoss>(reduction);
            expected_operation = "torch.nn.functional.mse_loss";
        } else if (loss_type == "l1") {
            loss = std::make_unique<cyxwiz::L1Loss>(reduction);
            expected_operation = "torch.nn.functional.l1_loss";
        } else if (loss_type == "smooth_l1") {
            loss = std::make_unique<cyxwiz::SmoothL1Loss>(parameter, reduction);
            expected_operation = "torch.nn.functional.smooth_l1_loss";
        } else {
            Check(loss_type == "huber", name + " loss type mismatch");
            loss = std::make_unique<cyxwiz::HuberLoss>(parameter, reduction);
            expected_operation = "torch.nn.functional.huber_loss";
        }
        Check(test_case.value("operation", "") == expected_operation,
              name + " operation mismatch");

        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss->Forward(predictions, targets);
        const auto actual_gradient = loss->Backward(predictions, targets);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              name + " materialized a tensor during compute");

        const auto& expected_loss = test_case.at("expected").at("loss");
        if (expected_loss.value("non_finite", "") == "nan") {
            Check(actual_loss.Shape() ==
                      expected_loss.at("shape").get<std::vector<size_t>>(),
                  name + " forward shape mismatch");
            const cyxwiz::ScopedArrayFireHostSyncAttribution output_readback(
                cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump,
                name + " non-finite forward readback");
            Check(std::isnan(actual_loss.ReadData<float>()[0]),
                  name + " forward expected NaN");
        } else {
            CheckTensor(actual_loss, expected_loss,
                        ReadTolerance(test_case), name + " forward");
        }
        CheckTensor(actual_gradient,
                    test_case.at("expected").at("prediction_gradient"),
                    ReadTolerance(test_case), name + " backward");
    }
}

std::unique_ptr<cyxwiz::RegressionLoss> MakeRegressionLoss(const std::string& loss_type,
                                                          cyxwiz::Reduction reduction, float parameter) {
    if (loss_type == "mse") return std::make_unique<cyxwiz::MSELoss>(reduction);
    if (loss_type == "l1") return std::make_unique<cyxwiz::L1Loss>(reduction);
    if (loss_type == "smooth_l1") return std::make_unique<cyxwiz::SmoothL1Loss>(parameter, reduction);
    Check(loss_type == "huber", "masked regression loss type " + loss_type);
    return std::make_unique<cyxwiz::HuberLoss>(parameter, reduction);
}

std::shared_ptr<const cyxwiz::SequenceLengths> MaskLengths(const std::vector<int32_t>& lengths, size_t steps) {
    cyxwiz::Tensor values({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32);
    return std::make_shared<const cyxwiz::SequenceLengths>(values, steps);
}

cyxwiz::Tensor DeviceFloatTensor(const std::vector<size_t>& shape, const std::vector<float>& values) {
    cyxwiz::Tensor host(shape, values.data(), cyxwiz::DataType::Float32);
    return cyxwiz::Tensor::FromSemanticArray(host.GetSemanticArray(), shape);
}

std::vector<float> ReadBack(const cyxwiz::Tensor& tensor, const std::string& context) {
    const cyxwiz::ScopedArrayFireHostSyncAttribution readback(cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump,
                                                              context);
    const float* values = tensor.ReadData<float>();
    return std::vector<float>(values, values + tensor.NumElements());
}

std::string ThrownText(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// TOFIX251 251.14: a padded target's regression loss is PyTorch's masked
// mean (level 1, fixture masked_regression_loss_matrix_f32): only each row's
// real steps count, the count of real elements is the loss's device
// denominator, a pad's values change nothing and its gradient is exactly 0,
// all rows full is the unmasked loss, and nothing is read back.
void TestMaskedRegressionLossParity(const json& cases) {
    const auto& matrix = cases.at("masked_regression_loss_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(), "masked regression loss matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = "masked " + test_case.at("name").get<std::string>();
        const auto shape = ReadShape(test_case.at("predictions"), name + " predictions");
        const auto prediction_values = ReadFloatValues(test_case.at("predictions"), name + " predictions");
        const auto target_values = ReadFloatValues(test_case.at("targets"), name + " targets");
        const auto lengths = test_case.at("lengths").get<std::vector<int32_t>>();
        const auto reduction = ParseReduction(test_case.at("reduction").get<std::string>());
        const float parameter = test_case.at("parameter").get<float>();
        const std::string loss_type = test_case.at("loss_type").get<std::string>();
        const auto tolerance = ReadTolerance(test_case);
        const size_t batch = shape[0], steps = shape[1];
        const size_t features = prediction_values.size() / (batch * steps);
        auto is_pad = [&](size_t i) {
            const size_t row = i / (steps * features), step = (i / features) % steps;
            return static_cast<int32_t>(step) >= lengths[row];
        };

        const cyxwiz::Tensor predictions = DeviceFloatTensor(shape, prediction_values);
        const cyxwiz::Tensor targets = DeviceFloatTensor(shape, target_values);
        auto loss = MakeRegressionLoss(loss_type, reduction, parameter);
        loss->SetSequenceLengths(MaskLengths(lengths, steps));

        const size_t host_sync_count_before = g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss->Forward(predictions, targets);
        const cyxwiz::Tensor* denominator = loss->GetLastMeanReductionDenominator();
        const auto actual_gradient = loss->Backward(predictions, targets);
        Check(g_host_sync_events == nullptr || g_host_sync_events->size() == host_sync_count_before,
              name + " read a value back from the device");

        CheckTensor(actual_loss, test_case.at("expected").at("loss"), tolerance, name + " forward");
        CheckTensor(actual_gradient, test_case.at("expected").at("prediction_gradient"), tolerance,
                    name + " backward");
        if (reduction == cyxwiz::Reduction::Mean) {
            Check(denominator != nullptr, name + " gives no device denominator");
            Check(ReadBack(*denominator, name + " denominator")[0] ==
                      test_case.at("expected").at("real_elements").get<float>(),
                  name + " denominator is not the count of real elements");
        } else {
            Check(denominator == nullptr, name + " gives a denominator for a reduction other than mean");
        }
        const auto gradient = ReadBack(actual_gradient, name + " gradient");
        for (size_t i = 0; i < gradient.size(); ++i) {
            if (is_pad(i)) Check(gradient[i] == 0.0f, name + " pad gradient " + std::to_string(i) + " is not 0");
        }

        // Other values on the pads: the loss and every gradient as before.
        std::vector<float> other_predictions = prediction_values, other_targets = target_values;
        for (size_t i = 0; i < other_predictions.size(); ++i) {
            if (!is_pad(i)) continue;
            other_predictions[i] += 7.0f;
            other_targets[i] -= 5.0f;
        }
        const auto moved_loss = loss->Forward(DeviceFloatTensor(shape, other_predictions),
                                              DeviceFloatTensor(shape, other_targets));
        const auto moved_gradient = loss->Backward(DeviceFloatTensor(shape, other_predictions),
                                                   DeviceFloatTensor(shape, other_targets));
        CheckTensor(moved_loss, test_case.at("expected").at("loss"), tolerance, name + " forward, other pad values");
        CheckTensor(moved_gradient, test_case.at("expected").at("prediction_gradient"), tolerance,
                    name + " backward, other pad values");

        // Every row full: the loss without lengths.
        if (*std::min_element(lengths.begin(), lengths.end()) == static_cast<int32_t>(steps)) {
            auto plain = MakeRegressionLoss(loss_type, reduction, parameter);
            const auto plain_loss = ReadBack(plain->Forward(predictions, targets), name + " unmasked forward");
            const auto plain_gradient = ReadBack(plain->Backward(predictions, targets), name + " unmasked backward");
            const auto masked_loss = ReadBack(actual_loss, name + " masked forward");
            for (size_t i = 0; i < plain_loss.size(); ++i)
                CheckNear(masked_loss[i], plain_loss[i], tolerance, name + " all rows full against unmasked");
            for (size_t i = 0; i < plain_gradient.size(); ++i)
                CheckNear(gradient[i], plain_gradient[i], tolerance, name + " all rows full gradient against unmasked");
        }
    }
}

// The lengths a regression loss keeps (lead's ruling on Q2): kept for every
// call until the next SetSequenceLengths, cleared by null, so a batch
// without lengths after a masked one reads every element as a loss that
// never had any. A batch with no real element gives 0, 0 and a count of 0.
// The refusals name the loss and the shapes.
void TestMaskedRegressionLossLengths() {
    const std::vector<size_t> shape = {2, 3};
    const std::vector<float> prediction_values = {1.0f, -2.0f, 3.0f, 0.5f, 4.0f, -1.0f};
    const std::vector<float> target_values = {0.0f, 1.0f, 0.0f, 2.0f, 0.0f, 0.0f};
    const cyxwiz::Tensor predictions = DeviceFloatTensor(shape, prediction_values);
    const cyxwiz::Tensor targets = DeviceFloatTensor(shape, target_values);

    cyxwiz::MSELoss loss(cyxwiz::Reduction::Mean);
    loss.SetSequenceLengths(MaskLengths({1, 2}, 3));
    const float masked = ReadBack(loss.Forward(predictions, targets), "kept lengths, first")[0];
    // (1 - 0)^2 and (0.5 - 2)^2, (4 - 0)^2 over 3 real elements.
    CheckNear(masked, (1.0f + 2.25f + 16.0f) / 3.0f, 1e-6f, "masked mean of a 2 x 3 batch");
    const float again = ReadBack(loss.Forward(predictions, targets), "kept lengths, second")[0];
    Check(again == masked, "the lengths are not kept for the next forward");

    loss.SetSequenceLengths(nullptr);
    const auto cleared = ReadBack(loss.Forward(predictions, targets), "cleared lengths");
    Check(loss.GetLastMeanReductionDenominator() == nullptr, "an unmasked forward keeps the last denominator");
    const auto cleared_gradient = ReadBack(loss.Backward(predictions, targets), "cleared lengths gradient");
    cyxwiz::MSELoss fresh(cyxwiz::Reduction::Mean);
    const auto plain = ReadBack(fresh.Forward(predictions, targets), "never masked");
    const auto plain_gradient = ReadBack(fresh.Backward(predictions, targets), "never masked gradient");
    Check(cleared == plain && cleared_gradient == plain_gradient,
          "a batch without lengths after a masked one does not read every element");

    for (auto reduction : {cyxwiz::Reduction::Mean, cyxwiz::Reduction::Sum}) {
        cyxwiz::L1Loss empty(reduction);
        empty.SetSequenceLengths(MaskLengths({0, 0}, 3));
        const auto value = ReadBack(empty.Forward(predictions, targets), "no real element");
        Check(std::isfinite(value[0]) && value[0] == 0.0f, "a batch with no real element does not give loss 0");
        if (reduction == cyxwiz::Reduction::Mean) {
            Check(ReadBack(*empty.GetLastMeanReductionDenominator(), "no real element count")[0] == 0.0f,
                  "a batch with no real element does not weigh 0");
        }
        for (float g : ReadBack(empty.Backward(predictions, targets), "no real element gradient"))
            Check(g == 0.0f, "a batch with no real element gives a gradient other than 0");
    }

    cyxwiz::L1Loss refuses(cyxwiz::Reduction::Mean);
    refuses.SetSequenceLengths(MaskLengths({1, 2}, 3));
    const cyxwiz::Tensor flat_targets = DeviceFloatTensor({2}, {0.0f, 1.0f});
    std::string text = ThrownText([&] { refuses.Forward(flat_targets, flat_targets); });
    Check(text == "L1 Loss: the targets [2] have no step axis, and lengths were given (a masked loss reads "
                  "[batch, steps, ...])",
          "targets without steps: " + text);
    const cyxwiz::Tensor longer = DeviceFloatTensor({2, 4}, std::vector<float>(8, 0.0f));
    text = ThrownText([&] { refuses.Forward(longer, targets); });
    Check(text == "L1 Loss: the predictions have 4 steps and the targets 3. A masked loss compares step by step: "
                  "the model's output must have the targets' steps",
          "other steps: " + text);
    text = ThrownText([&] { refuses.Backward(longer, targets); });
    Check(text.find("the predictions have 4 steps and the targets 3") != std::string::npos,
          "other steps in backward: " + text);
    const cyxwiz::Tensor wider = DeviceFloatTensor({2, 3, 2}, std::vector<float>(12, 0.0f));
    text = ThrownText([&] { refuses.Forward(wider, targets); });
    Check(text == "L1 Loss requires matching prediction and target shapes: the predictions are [2, 3, 2] and the "
                  "targets [2, 3]",
          "other shapes: " + text);
    refuses.SetSequenceLengths(MaskLengths({1, 2, 3}, 3));
    text = ThrownText([&] { refuses.Forward(predictions, targets); });
    Check(text == "L1 Loss: the lengths are for 3 rows of 3 steps, and the targets are [2, 3]",
          "lengths of another batch: " + text);
}

void TestProbabilityLossParity(const json& cases) {
    const auto& matrix = cases.at("probability_loss_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(),
          "probability loss matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32",
              name + " dtype mismatch");
        const auto prediction_values = ReadFloatValues(
            test_case.at("predictions"), name + " predictions");
        const auto target_values =
            ReadFloatValues(test_case.at("targets"), name + " targets");
        cyxwiz::Tensor predictions(
            ReadShape(test_case.at("predictions"), name),
            prediction_values.data(), cyxwiz::DataType::Float32);
        cyxwiz::Tensor targets(
            ReadShape(test_case.at("targets"), name), target_values.data(),
            cyxwiz::DataType::Float32);
        predictions = cyxwiz::Tensor::FromSemanticArray(
            predictions.GetSemanticArray(), predictions.Shape());
        targets = cyxwiz::Tensor::FromSemanticArray(
            targets.GetSemanticArray(), targets.Shape());

        const auto reduction = ParseReduction(
            test_case.at("reduction").get<std::string>());
        const std::string loss_type =
            test_case.at("loss_type").get<std::string>();
        std::unique_ptr<cyxwiz::Loss> loss;
        std::string expected_operation;
        if (loss_type == "bce") {
            loss = std::make_unique<cyxwiz::BCELoss>(reduction);
            expected_operation =
                "torch.nn.functional.binary_cross_entropy";
        } else if (loss_type == "bce_with_logits") {
            loss = std::make_unique<cyxwiz::BCEWithLogitsLoss>(
                reduction, test_case.at("pos_weight").get<float>(),
                test_case.at("label_smoothing").get<float>());
            expected_operation =
                "torch.nn.functional.binary_cross_entropy_with_logits";
        } else {
            Check(loss_type == "kl_div", name + " loss type mismatch");
            loss = std::make_unique<cyxwiz::KLDivLoss>(
                reduction, test_case.at("log_target").get<bool>());
            expected_operation = "torch.nn.functional.kl_div";
        }
        Check(test_case.value("operation", "") == expected_operation,
              name + " operation mismatch");

        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss->Forward(predictions, targets);
        const auto actual_gradient = loss->Backward(predictions, targets);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              name + " materialized a tensor during compute");
        CheckTensor(actual_loss, test_case.at("expected").at("loss"),
                    ReadTolerance(test_case), name + " forward");
        CheckTensor(actual_gradient,
                    test_case.at("expected").at("prediction_gradient"),
                    ReadTolerance(test_case), name + " backward");
    }
}

void TestOverlapLossParity(const json& cases) {
    const auto& matrix = cases.at("overlap_loss_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(),
          "overlap loss matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32",
              name + " dtype mismatch");
        const auto prediction_values = ReadFloatValues(
            test_case.at("predictions"), name + " predictions");
        const auto target_values =
            ReadFloatValues(test_case.at("targets"), name + " targets");
        cyxwiz::Tensor predictions(
            ReadShape(test_case.at("predictions"), name),
            prediction_values.data(), cyxwiz::DataType::Float32);
        cyxwiz::Tensor targets(
            ReadShape(test_case.at("targets"), name), target_values.data(),
            cyxwiz::DataType::Float32);
        predictions = cyxwiz::Tensor::FromSemanticArray(
            predictions.GetSemanticArray(), predictions.Shape());
        targets = cyxwiz::Tensor::FromSemanticArray(
            targets.GetSemanticArray(), targets.Shape());

        const auto reduction = ParseReduction(
            test_case.at("reduction").get<std::string>());
        const float smooth = test_case.at("smooth").get<float>();
        const std::string loss_type =
            test_case.at("loss_type").get<std::string>();
        std::unique_ptr<cyxwiz::Loss> loss;
        std::string expected_operation;
        if (loss_type == "soft_dice") {
            loss = std::make_unique<cyxwiz::SoftDiceLoss>(
                reduction, smooth);
            expected_operation = "pytorch_explicit_soft_dice_loss";
        } else if (loss_type == "tversky") {
            loss = std::make_unique<cyxwiz::TverskyLoss>(
                reduction,
                test_case.at("alpha").get<float>(),
                test_case.at("beta").get<float>(),
                smooth);
            expected_operation = "pytorch_explicit_tversky_loss";
        } else {
            Check(loss_type == "jaccard", name + " loss type mismatch");
            loss = std::make_unique<cyxwiz::JaccardLoss>(
                reduction, smooth);
            expected_operation = "pytorch_explicit_jaccard_loss";
        }
        Check(test_case.value("operation", "") == expected_operation,
              name + " operation mismatch");

        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss->Forward(predictions, targets);
        const auto actual_gradient = loss->Backward(predictions, targets);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              name + " materialized a tensor during compute");
        CheckTensor(actual_loss, test_case.at("expected").at("loss"),
                    ReadTolerance(test_case), name + " forward");
        CheckTensor(actual_gradient,
                    test_case.at("expected").at("prediction_gradient"),
                    ReadTolerance(test_case), name + " backward");
    }
}

void TestMetricLearningLossParity(const json& cases) {
    const auto& matrix = cases.at("metric_learning_loss_matrix_f32");
    Check(matrix.is_array() && matrix.size() == 12,
          "metric-learning loss matrix fixture must contain 12 cases");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32", name + " dtype mismatch");
        const auto reduction = ParseReduction(test_case.at("reduction").get<std::string>());
        const float margin = test_case.at("margin").get<float>();
        const std::string loss_type = test_case.at("loss_type").get<std::string>();
        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();

        cyxwiz::Tensor actual_loss;
        cyxwiz::Tensor actual_first_gradient;
        cyxwiz::Tensor actual_second_gradient;
        cyxwiz::Tensor actual_third_gradient;
        if (loss_type == "cosine_embedding" || loss_type == "contrastive") {
            const auto x1 = FloatTensorFromFixture(test_case.at("x1"), name + " x1");
            const auto x2 = FloatTensorFromFixture(test_case.at("x2"), name + " x2");
            const auto labels = FloatTensorFromFixture(test_case.at("labels"), name + " labels");
            if (loss_type == "cosine_embedding") {
                Check(test_case.value("operation", "") ==
                          "torch.nn.functional.cosine_embedding_loss",
                      name + " operation mismatch");
                cyxwiz::CosineEmbeddingLoss loss(margin, reduction);
                loss.SetLabels(labels);
                actual_loss = loss.Forward(x1, x2);
                actual_first_gradient = loss.Backward(x1, x2);
                cyxwiz::CosineEmbeddingLoss swapped(margin, reduction);
                swapped.SetLabels(labels);
                actual_second_gradient = swapped.Backward(x2, x1);
            } else {
                Check(test_case.value("operation", "") == "pytorch_explicit_contrastive_loss",
                      name + " operation mismatch");
                cyxwiz::ContrastiveLoss loss(margin, reduction);
                loss.SetLabels(labels);
                actual_loss = loss.Forward(x1, x2);
                actual_first_gradient = loss.Backward(x1, x2);
                cyxwiz::ContrastiveLoss swapped(margin, reduction);
                swapped.SetLabels(labels);
                actual_second_gradient = swapped.Backward(x2, x1);
            }
        } else {
            Check(loss_type == "triplet", name + " loss type mismatch");
            const auto anchor = FloatTensorFromFixture(test_case.at("anchor"), name + " anchor");
            const auto positive =
                FloatTensorFromFixture(test_case.at("positive"), name + " positive");
            const auto negative =
                FloatTensorFromFixture(test_case.at("negative"), name + " negative");
            const std::string distance_type = test_case.at("distance_type").get<std::string>();
            const auto backend_distance = distance_type == "euclidean"
                                              ? cyxwiz::TripletLoss::DistanceType::Euclidean
                                              : cyxwiz::TripletLoss::DistanceType::Cosine;
            Check(test_case.value("operation", "") ==
                      (distance_type == "euclidean"
                           ? "torch.nn.functional.triplet_margin_loss"
                           : "pytorch_explicit_smooth_cosine_triplet_loss"),
                  name + " operation mismatch");
            cyxwiz::TripletLoss loss(margin, backend_distance, reduction);
            loss.SetNegative(negative);
            actual_loss = loss.Forward(anchor, positive);
            const auto gradients = loss.BackwardAll(anchor, positive);
            actual_first_gradient = gradients.anchor;
            actual_second_gradient = gradients.positive;
            actual_third_gradient = gradients.negative;
        }

        Check(g_host_sync_events == nullptr || g_host_sync_events->size() == host_sync_count_before,
              name + " materialized a tensor during compute");
        const auto tolerance = ReadTolerance(test_case);
        CheckTensor(actual_loss, test_case.at("expected").at("loss"), tolerance, name + " forward");
        if (loss_type == "triplet") {
            CheckTensor(actual_first_gradient, test_case.at("expected").at("anchor_gradient"),
                        tolerance, name + " anchor backward");
            CheckTensor(actual_second_gradient, test_case.at("expected").at("positive_gradient"),
                        tolerance, name + " positive backward");
            CheckTensor(actual_third_gradient, test_case.at("expected").at("negative_gradient"),
                        tolerance, name + " negative backward");
        } else {
            CheckTensor(actual_first_gradient, test_case.at("expected").at("x1_gradient"),
                        tolerance, name + " x1 backward");
            CheckTensor(actual_second_gradient, test_case.at("expected").at("x2_gradient"),
                        tolerance, name + " x2 backward");
        }
    }
}

void TestMetricLearningMetricParity(const json& cases) {
    const auto& matrix = cases.at("metric_learning_metric_matrix_f32");
    const auto& pair_cases = matrix.at("pair_cases");
    const auto& retrieval_cases = matrix.at("retrieval_cases");
    Check(pair_cases.is_array() && pair_cases.size() == 2,
          "metric-learning pair metric fixture must contain two cases");
    Check(retrieval_cases.is_array() && retrieval_cases.size() == 2,
          "metric-learning retrieval fixture must contain two cases");

    for (const auto& test_case : pair_cases) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32" &&
                  test_case.value("operation", "") ==
                      "torch.linalg.vector_norm + threshold agreement",
              name + " metric fixture metadata mismatch");
        const std::string convention_name =
            test_case.at("convention").get<std::string>();
        const auto convention =
            convention_name == "contrastive_zero_similar"
                ? cyxwiz::MetricLearningLabelConvention::
                      ContrastiveZeroSimilarOneDissimilar
                : cyxwiz::MetricLearningLabelConvention::
                      CosineOneSimilarNegativeOneDissimilar;
        Check(convention_name == "contrastive_zero_similar" ||
                  convention_name == "cosine_one_similar",
              name + " metric fixture convention mismatch");
        const size_t host_sync_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto result = cyxwiz::ComputePairDistanceMetrics(
            FloatTensorFromFixture(test_case.at("left"), name + " left"),
            FloatTensorFromFixture(test_case.at("right"), name + " right"),
            FloatTensorFromFixture(test_case.at("labels"), name + " labels"),
            convention,
            test_case.at("threshold").get<double>());
        Check(g_host_sync_events != nullptr &&
                  g_host_sync_events->size() == host_sync_before + 2,
              name + " metric must perform two bounded readbacks");
        Check(IsDeclaredMetricReadback(
                  g_host_sync_events->at(host_sync_before)) &&
                  g_host_sync_events->at(host_sync_before)
                          .attribution_category ==
                      "metric_input_validation",
              name + " metric label validation readback mismatch");
        Check(IsDeclaredMetricReadback(
                  g_host_sync_events->at(host_sync_before + 1)) &&
                  g_host_sync_events->at(host_sync_before + 1)
                          .attribution_operation ==
                      "MetricLearning::PairDistance",
              name + " metric aggregate readback mismatch");

        const auto& expected = test_case.at("expected");
        const auto tolerance = ReadTolerance(test_case);
        Check(result.pair_count ==
                  expected.at("pair_count").get<size_t>() &&
                  result.positive_count ==
                      expected.at("positive_count").get<size_t>() &&
                  result.negative_count ==
                      expected.at("negative_count").get<size_t>(),
              name + " metric counts mismatch");
        CheckNear(static_cast<float>(result.accuracy),
                  expected.at("accuracy").get<float>(),
                  tolerance,
                  name + " metric accuracy");
        CheckNear(static_cast<float>(result.positive_distance_mean),
                  expected.at("positive_distance_mean").get<float>(),
                  tolerance,
                  name + " metric positive distance mean");
        CheckNear(static_cast<float>(result.negative_distance_mean),
                  expected.at("negative_distance_mean").get<float>(),
                  tolerance,
                  name + " metric negative distance mean");
    }

    for (const auto& test_case : retrieval_cases) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32" &&
                  test_case.value("class_id_dtype", "") == "int64" &&
                  test_case.value("operation", "") ==
                      "torch.cdist + stable argsort retrieval ranks",
              name + " retrieval fixture metadata mismatch");
        const size_t host_sync_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto result = cyxwiz::ComputeRetrievalMetrics(
            FloatTensorFromFixture(
                test_case.at("embeddings"), name + " embeddings"),
            Int64TensorFromFixture(
                test_case.at("class_ids"), name + " class IDs"),
            test_case.at("k").get<size_t>());
        Check(g_host_sync_events != nullptr &&
                  g_host_sync_events->size() == host_sync_before + 1 &&
                  IsDeclaredMetricReadback(
                      g_host_sync_events->at(host_sync_before)) &&
                  g_host_sync_events->at(host_sync_before)
                          .attribution_operation ==
                      "MetricLearning::Retrieval",
              name + " retrieval aggregate readback mismatch");

        const auto& expected = test_case.at("expected");
        const auto tolerance = ReadTolerance(test_case);
        Check(result.query_count ==
                  expected.at("query_count").get<size_t>() &&
                  result.k == expected.at("effective_k").get<size_t>(),
              name + " retrieval count/k mismatch");
        CheckNear(static_cast<float>(result.recall_at_k),
                  expected.at("recall_at_k").get<float>(),
                  tolerance,
                  name + " retrieval recall@k");
        CheckNear(static_cast<float>(result.mean_reciprocal_rank),
                  expected.at("mean_reciprocal_rank").get<float>(),
                  tolerance,
                  name + " retrieval MRR");
        CheckNear(
            static_cast<float>(result.nearest_neighbor_class_agreement),
            expected.at("nearest_neighbor_class_agreement").get<float>(),
            tolerance,
            name + " retrieval nearest-neighbor agreement");
    }
}

void TestOverlapLinearMultiBatchUpdateParity(const json& cases) {
    const auto& test_case = cases.at("overlap_linear_multibatch_sgd_f32");
    Check(test_case.value("operation", "") ==
              "PyTorch explicit SoftDice + nn.Linear + optim.SGD" &&
              test_case.value("dtype", "") == "float32" &&
              test_case.value("reduction", "") == "mean",
          "overlap multi-batch fixture metadata mismatch");
    const auto tolerance = ReadTolerance(test_case);
    const auto weight_shape = ReadShape(
        test_case.at("initial").at("weight"),
        "overlap multi-batch initial weight");
    cyxwiz::LinearLayer linear(weight_shape[1], weight_shape[0], true);
    linear.SetParameters({
        {"weight", FloatTensorFromFixture(
                       test_case.at("initial").at("weight"),
                       "overlap multi-batch initial weight")},
        {"bias", FloatTensorFromFixture(
                     test_case.at("initial").at("bias"),
                     "overlap multi-batch initial bias")},
    });
    cyxwiz::SoftDiceLoss loss(
        cyxwiz::Reduction::Mean, test_case.at("smooth").get<float>());
    cyxwiz::SGDOptimizer optimizer(
        test_case.at("learning_rate").get<double>());

    size_t step_index = 0;
    for (const auto& step : test_case.at("steps")) {
        const std::string label =
            "overlap multi-batch step " + std::to_string(step_index + 1);
        const auto input = FloatTensorFromFixture(
            step.at("input"), label + " input");
        const auto targets = FloatTensorFromFixture(
            step.at("targets"), label + " targets");
        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto output = linear.Forward(input);
        const auto actual_loss = loss.Forward(output, targets);
        const auto grad_output = loss.Backward(output, targets);
        const auto grad_input = linear.Backward(grad_output);
        const auto gradients = linear.GetGradients();
        auto parameters = linear.GetParameters();
        optimizer.Step(parameters, gradients);
        linear.SetParameters(parameters);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              label + " materialized a tensor during compute");

        CheckTensor(output, step.at("expected").at("output"), tolerance,
                    label + " output");
        CheckTensor(actual_loss, step.at("expected").at("loss"), tolerance,
                    label + " loss");
        CheckTensor(grad_output, step.at("expected").at("grad_output"),
                    tolerance, label + " loss gradient");
        CheckTensor(grad_input, step.at("expected").at("grad_input"),
                    tolerance, label + " input gradient");
        CheckTensor(gradients.at("weight"),
                    step.at("expected").at("grad_weight"), tolerance,
                    label + " weight gradient");
        CheckTensor(gradients.at("bias"),
                    step.at("expected").at("grad_bias"), tolerance,
                    label + " bias gradient");
        CheckTensor(parameters.at("weight"),
                    step.at("expected").at("updated_weight"), tolerance,
                    label + " updated weight");
        CheckTensor(parameters.at("bias"),
                    step.at("expected").at("updated_bias"), tolerance,
                    label + " updated bias");
        ++step_index;
        Check(optimizer.GetStepCount() == static_cast<int>(step_index),
              label + " optimizer step count mismatch");
    }
}

void TestCrossEntropyLabelResidency() {
    using namespace cyxwiz;
    Check(g_host_sync_events != nullptr, "CE label residency requires a host-sync observer");
    const auto logits = DeviceFloatTensor({2, 2}, {0.f, 0.f, 0.f, 0.f});
    const int32_t ids[] = {0, -100};
    Tensor labels({2}, ids, DataType::Int32);
    CrossEntropyLoss loss(Reduction::Mean, -100);
    const auto check_batch = [&](bool device_only, float valid, const std::vector<float>& expected) {
        const size_t before = g_host_sync_events->size();
        const auto value = loss.Forward(logits, labels);
        const auto gradient = loss.Backward(logits, labels);
        const bool scalar = device_only && CurrentArrayFireBackendName() == "opencl";
        Check(g_host_sync_events->size() == before + (scalar ? 1 : 0) &&
                  (!scalar || IsClassValidationScalar(g_host_sync_events->at(before))),
              "CE must validate current host labels without a readback and leave device-only labels resident");
        const auto* denominator = loss.GetLastMeanReductionDenominator();
        Check(denominator && ReadBack(*denominator, "CE valid count")[0] == valid,
              "CE must count the current batch's non-ignored labels");
        CheckNear(ReadBack(value, "CE mean")[0], std::log(2.f), 1e-6f, "CE uniform logits");
        const auto actual = ReadBack(gradient, "CE label residency gradient");
        Check(actual.size() == expected.size(), "CE gradient size mismatch");
        for (size_t i = 0; i < actual.size(); ++i)
            CheckNear(actual[i], expected[i], 1e-6f, "CE current label gradient");
    };
    check_batch(false, 1.f, {-.5f, .5f, 0.f, 0.f});
    labels.MutableData<int32_t>()[1] = 1;
    check_batch(false, 2.f, {-.25f, .25f, .25f, -.25f});
    // A change between Forward and Backward must discard the all-valid
    // shortcut as well as the old target indices and mean denominator.
    const size_t before_mutation = g_host_sync_events->size();
    loss.Forward(logits, labels);
    labels.MutableData<int32_t>()[1] = -100;
    const auto changed = loss.Backward(logits, labels);
    Check(g_host_sync_events->size() == before_mutation, "CE changed host labels triggered a readback");
    const auto changed_gradient = ReadBack(changed, "CE changed target gradient");
    const std::vector<float> expected_changed = {-.5f, .5f, 0.f, 0.f};
    Check(changed_gradient.size() == expected_changed.size(), "CE changed target gradient size mismatch");
    for (size_t i = 0; i < expected_changed.size(); ++i)
        CheckNear(changed_gradient[i], expected_changed[i], 1e-6f, "CE gradient after changing labels");
    // Replacing the device view invalidates this tensor's old host labels.
    const int32_t replacement[] = {-100, 0};
    labels.SetFromSemanticArray(Tensor({2}, replacement, DataType::Int32).GetSemanticArray(), {2});
    check_batch(true, 1.f, {0.f, 0.f, -.5f, .5f});

    // Both IDs would become acceptable if narrowed before validation.
    const int64_t invalid[] = {int64_t{1} << 32, (int64_t{1} << 32) - 100};
    const Tensor bad({2}, invalid, DataType::Int64);
    const size_t before = g_host_sync_events->size();
    const auto error = ThrownText([&] { loss.Forward(logits, bad); });
    Check(error.find("CrossEntropy: target class 4294967296 is outside the 2 classes") != std::string::npos &&
              !loss.GetLastMeanReductionDenominator() && g_host_sync_events->size() == before,
          "CE must report the first invalid Int64 host label without narrowing, readback or a stale count");
}

void TestCrossEntropyAllValidRows() {
    using namespace cyxwiz;
    struct Rows final : LossTrace {
        Tensor terms, mass, valid;
        bool has_denominator = false;
        int calls = 0;
        void OnCrossEntropy(const Loss*, const af::array& losses, const af::array& weights,
                            const af::array& mask, const af::array* denominator,
                            const af::array&, float) noexcept override try {
            terms = Tensor::FromSemanticArray(losses, {3});
            mass = Tensor::FromSemanticArray(weights, {3});
            valid = Tensor::FromSemanticArray(mask, {3});
            has_denominator = denominator != nullptr;
            ++calls;
        } catch (...) {
            calls = -1;
        }
    };
    // A non-power-of-two batch distinguishes a scalar mean from the sum.
    const auto logits = DeviceFloatTensor({3, 2}, std::vector<float>(6, 0.f));
    const int32_t ids[] = {0, 1, 0};
    const Tensor labels({3}, ids, DataType::Int32);
    for (const auto reduction : {Reduction::Mean, Reduction::Sum}) {
        CrossEntropyLoss loss(reduction);
        const bool mean = reduction == Reduction::Mean;
        const size_t before = g_host_sync_events->size();
        Rows rows;
        struct RestoreTrace {
            LossTrace* previous;
            ~RestoreTrace() { ExchangeLossTrace(previous); }
        } restore{ExchangeLossTrace(&rows)};
        const auto value = loss.Forward(logits, labels);
        const auto gradient = loss.Backward(logits, labels);
        Check(g_host_sync_events->size() == before, "CE all-valid rows triggered a readback");
        Check(rows.calls == 1 && rows.has_denominator == mean, "CE all-valid trace reduction");
        Check(ReadBack(rows.mass, "CE trace mass") == std::vector<float>(3, 1.f) &&
                  ReadBack(rows.valid, "CE trace validity") == std::vector<float>(3, 1.f),
              "CE all-valid trace must keep unit mass and validity for each row");
        for (float term : ReadBack(rows.terms, "CE trace loss"))
            CheckNear(term, std::log(2.f), 1e-6f, "CE all-valid trace row loss");
        CheckNear(ReadBack(value, "CE all-valid loss")[0], (mean ? 1.f : 3.f) * std::log(2.f),
                  1e-6f, "CE all-valid reduced loss");
        const auto actual = ReadBack(gradient, "CE all-valid gradient");
        Check(actual.size() == 6, "CE all-valid gradient size");
        for (size_t i = 0; i < actual.size(); ++i) {
            const float delta = ids[i / 2] == static_cast<int32_t>(i % 2) ? -.5f : .5f;
            CheckNear(actual[i], mean ? delta / 3.f : delta, 1e-6f, "CE all-valid gradient");
        }
    }
}

void TestCrossEntropyCachedRowLogarithms() {
    using namespace cyxwiz;
    // At these offsets, adding log(2) to the row maximum in Float32
    // would erase it. The last row also catches broadcasting one row's
    // denominator to the others. Its class probabilities are 3/4 and 1/4.
    const auto logits = DeviceFloatTensor({3, 2}, {5e7f, 5e7f, -5e7f, -5e7f, std::log(3.f), 0.f});
    for (const bool masked : {false, true}) {
        const int32_t ids[] = {0, masked ? -100 : 1, 1};
        const Tensor labels({3}, ids, DataType::Int32);
        for (const auto reduction : {Reduction::Mean, Reduction::Sum, Reduction::None}) {
            CrossEntropyLoss loss(reduction);
            const float divisor = reduction == Reduction::Mean ? (masked ? 2.f : 3.f) : 1.f;
            const size_t before = g_host_sync_events->size();
            const auto value = loss.Forward(logits, labels);
            const auto cached = loss.Backward(logits, labels);
            const auto repeated = loss.Backward(logits, labels);
            Check(g_host_sync_events->size() == before, "CE cached or repeated backward read a tensor");
            const auto actual = ReadBack(value, "CE offset loss");
            if (reduction == Reduction::None) {
                Check(value.Shape() == std::vector<size_t>{3}, "CE unreduced rows");
                CheckNear(actual[0], std::log(2.f), 1e-6f, "CE positive offset");
                CheckNear(actual[1], masked ? 0.f : std::log(2.f), 1e-6f, "CE negative offset");
                CheckNear(actual[2], std::log(4.f), 1e-6f, "CE unequal logits");
            } else {
                Check(value.Shape() == std::vector<size_t>{1}, "CE scalar shape");
                CheckNear(actual[0], (masked ? 3.f : 4.f) * std::log(2.f) / divisor, 1e-6f, "CE offset loss");
            }
            const float expected[] = {-.5f, .5f, masked ? 0.f : .5f, masked ? 0.f : -.5f, .75f, -.75f};
            for (const auto* grad : {&cached, &repeated}) {
                Check(grad->Shape() == logits.Shape(), "CE gradient shape");
                const auto dx = ReadBack(*grad, "CE cached and repeated gradient");
                for (size_t i = 0; i < dx.size(); ++i)
                    CheckNear(dx[i], expected[i] / divisor, 1e-6f, "CE per-row gradient");
            }
        }
    }
    if (af::isDoubleAvailable(af::getDevice())) {
        const Tensor wide = Tensor::Zeros({3, 2}, DataType::Float64);
        const Tensor labels = Tensor::Zeros({3}, DataType::Int32);
        CrossEntropyLoss loss;
        Check(ThrownText([&] { loss.Forward(wide, labels); }).find("Float32 predictions") != std::string::npos &&
                  ThrownText([&] { loss.Backward(wide, labels); }).find("Float32 predictions") != std::string::npos,
              "CE rejects Float64 predictions instead of narrowing them for the row cache");
    }
}

void TestCrossEntropyMatrixParity(const json& cases) {
    TestCrossEntropyLabelResidency();
    TestCrossEntropyAllValidRows();
    TestCrossEntropyCachedRowLogarithms();
    const auto& matrix = cases.at("cross_entropy_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(),
          "CrossEntropy matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "torch.nn.functional.cross_entropy",
              name + " operation mismatch");
        Check(test_case.value("dtype", "") == "float32",
              name + " dtype mismatch");
        const auto logits = ReadFloatValues(test_case.at("logits"), name);
        cyxwiz::Tensor predictions(
            ReadShape(test_case.at("logits"), name), logits.data(),
            cyxwiz::DataType::Float32);

        const std::string target_form =
            test_case.at("target_form").get<std::string>();
        cyxwiz::Tensor targets;
        if (target_form == "index") {
            const auto values = ReadInt64Values(test_case.at("targets"), name);
            targets = cyxwiz::Tensor(
                ReadShape(test_case.at("targets"), name), values.data(),
                cyxwiz::DataType::Int64);
        } else {
            Check(target_form == "soft", name + " target form mismatch");
            const auto values = ReadFloatValues(test_case.at("targets"), name);
            targets = cyxwiz::Tensor(
                ReadShape(test_case.at("targets"), name), values.data(),
                cyxwiz::DataType::Float32);
        }

        // Re-wrap through the semantic ArrayFire view so the public inputs are
        // device-current and host-stale at the compute boundary. A supported
        // CrossEntropy shape must neither materialize them nor fall back.
        predictions = cyxwiz::Tensor::FromSemanticArray(
            predictions.GetSemanticArray(), predictions.Shape());
        targets = cyxwiz::Tensor::FromSemanticArray(
            targets.GetSemanticArray(), targets.Shape());

        cyxwiz::CrossEntropyLoss loss(
            ParseReduction(test_case.at("reduction").get<std::string>()),
            test_case.at("ignore_index").get<int>(),
            test_case.at("class_weights").get<std::vector<float>>(),
            test_case.at("label_smoothing").get<float>());
        // The small OpenCL head reports the range check and valid count
        // together. No logits, label tensors or backward reads are allowed.
        const bool scalar = cyxwiz::CurrentArrayFireBackendName() == "opencl" && target_form == "index" &&
                            predictions.Shape().size() == 2 && predictions.NumElements() <= 4096 &&
                            test_case.at("class_weights").empty() && test_case.at("label_smoothing").get<float>() == 0.f &&
                            loss.GetReduction() != cyxwiz::Reduction::None;
        const size_t before = g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss.Forward(predictions, targets);
        if (g_host_sync_events) {
            Check(g_host_sync_events->size() == before + (scalar ? 1 : 0),
                  name + " unexpected number of forward readbacks");
            if (scalar) Check(IsClassValidationScalar(g_host_sync_events->at(before)),
                              name + " expected one attributed Float32 validation scalar");
        }
        const auto actual_gradient = loss.Backward(predictions, targets);
        Check(g_host_sync_events == nullptr || g_host_sync_events->size() == before + (scalar ? 1 : 0),
              name + " materialized a tensor during backward");

        const auto& expected_loss = test_case.at("expected").at("loss");
        if (expected_loss.value("non_finite", "") == "nan") {
            Check(actual_loss.Shape() ==
                      expected_loss.at("shape").get<std::vector<size_t>>(),
                  name + " forward shape mismatch");
            const cyxwiz::ScopedArrayFireHostSyncAttribution output_readback(
                cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump,
                name + " non-finite forward readback");
            Check(std::isnan(actual_loss.ReadData<float>()[0]),
                  name + " forward expected NaN");
        } else {
            CheckTensor(actual_loss, expected_loss,
                        ReadTolerance(test_case), name + " forward");
        }
        CheckTensor(actual_gradient,
                    test_case.at("expected").at("logit_gradient"),
                    ReadTolerance(test_case), name + " backward");
    }
}

void TestNLLLossEdges() {
    using namespace cyxwiz;
    // The selected value alone matters. Ignore class 1 even when every
    // value in that position is non-finite. Unequal batch and time axes
    // catch a misplaced transpose in the class-last gather or scatter.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const Tensor scores = DeviceFloatTensor({2, 3, 3}, {
        -1.f, nan, -inf,   nan, -inf, nan,   -inf, nan, -3.f,
        nan, nan, nan,     nan, inf, -2.f,   -4.f, nan, inf});
    const int32_t ids[] = {0, 1, 2, 1, 2, 0};
    const Tensor labels({2, 3}, ids, DataType::Int32);
    for (const auto reduction : {Reduction::None, Reduction::Sum, Reduction::Mean}) {
        NLLLoss loss(reduction, 1);
        Check(!loss.GetLastMeanReductionDenominator(), "uninitialized NLL reported a denominator");
        const auto terms = loss.Forward(scores, labels);
        const auto* count = loss.GetLastMeanReductionDenominator();
        Check(reduction == Reduction::Mean ? count && ReadBack(*count, "NLL valid positions")[0] == 4.f
                                           : !count,
              "NLL mean weight must count only non-ignored targets");
        const auto expected = reduction == Reduction::None ? std::vector<float>{1, 0, 3, 0, 2, 4}
                              : std::vector<float>{reduction == Reduction::Sum ? 10.f : 2.5f};
        Check(ReadBack(terms, "NLL masked loss") == expected, "NLL non-target values must not affect the loss");
        const auto gradient = loss.Backward(scores, labels);
        std::vector<float> expected_gradient(scores.NumElements(), 0.f);
        for (size_t p = 0; p < labels.NumElements(); ++p)
            if (ids[p] != 1) expected_gradient[3 * p + ids[p]] = reduction == Reduction::Mean ? -.25f : -1.f;
        Check(gradient.Shape() == scores.Shape() && ReadBack(gradient, "NLL masked gradient") == expected_gradient,
              "NLL must write gradients only at valid class positions");
    }

    NLLLoss loss;
    const Tensor row = DeviceFloatTensor({1, 3}, {nan, -inf, -2.f});
    const int32_t zero = 0, one = 1;
    Check(std::isnan(ReadBack(loss.Forward(row, Tensor({1}, &zero, DataType::Int32)), "NLL selected NaN")[0]) &&
              ReadBack(loss.Forward(row, Tensor({1}, &one, DataType::Int32)), "NLL selected infinity")[0] == inf,
          "NLL must preserve selected non-finite log probabilities");
    for (const int64_t bad : {int64_t{-1}, int64_t{3}, int64_t{1} << 32, (int64_t{1} << 32) - 100}) {
        const Tensor target({1}, &bad, DataType::Int64);
        const ScopedArrayFireHostSyncAttribution readback(ArrayFireHostSyncCategory::DebugSampleDump,
                                                          "NLL invalid class diagnostic");
        const auto expected = "NLL: target class " + std::to_string(bad);
        Check(ThrownText([&] { loss.Backward(row, target); }).find(expected) != std::string::npos &&
                  ThrownText([&] { loss.Forward(row, target); }).find(expected) != std::string::npos,
              "NLL must validate class indices before narrowing in both directions");
        Check(!loss.GetLastMeanReductionDenominator(), "rejected NLL forward retained a stale count");
    }

    // The old classes-by-classes identity would exceed 16 GiB for one row.
    constexpr int classes = 65537;
    std::vector<float> values(classes, -4.f);
    values.back() = -2.f;
    const Tensor wide = DeviceFloatTensor({1, classes}, values);
    const int32_t last = classes - 1;
    const Tensor target({1}, &last, DataType::Int32);
    const auto gradient = loss.Backward(wide, target);
    Check(ReadBack(loss.Forward(wide, target), "NLL wide head")[0] == 2.f &&
              ReadBack(gradient.Slice(1, last, classes), "NLL last class")[0] == -1.f &&
              ReadBack(gradient.Sum(), "NLL gradient sum")[0] == -1.f,
          "NLL must support wide heads with one target and bounded readback");
}

void TestNLLLossParity(const json& cases) {
    TestNLLLossEdges();
    const auto& matrix = cases.at("nll_loss_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(),
          "NLL loss matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "torch.nn.functional.nll_loss",
              name + " operation mismatch");
        Check(test_case.value("dtype", "") == "float32" &&
                  test_case.value("target_dtype", "") == "int64",
              name + " dtype mismatch");
        const auto prediction_values = ReadFloatValues(
            test_case.at("log_probabilities"), name + " log probabilities");
        const auto target_values = ReadInt64Values(
            test_case.at("targets"), name + " targets");
        cyxwiz::Tensor predictions(
            ReadShape(test_case.at("log_probabilities"), name),
            prediction_values.data(), cyxwiz::DataType::Float32);
        cyxwiz::Tensor targets(
            ReadShape(test_case.at("targets"), name), target_values.data(),
            cyxwiz::DataType::Int64);
        predictions = cyxwiz::Tensor::FromSemanticArray(
            predictions.GetSemanticArray(), predictions.Shape());
        targets = cyxwiz::Tensor::FromSemanticArray(
            targets.GetSemanticArray(), targets.Shape());

        cyxwiz::NLLLoss loss(
            ParseReduction(test_case.at("reduction").get<std::string>()),
            test_case.at("ignore_index").get<int>());
        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss.Forward(predictions, targets);
        const auto actual_gradient = loss.Backward(predictions, targets);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              name + " materialized a tensor during compute");
        const auto& expected_loss = test_case.at("expected").at("loss");
        if (expected_loss.value("non_finite", "") == "nan") {
            Check(actual_loss.Shape() ==
                      expected_loss.at("shape").get<std::vector<size_t>>(),
                  name + " forward shape mismatch");
            const cyxwiz::ScopedArrayFireHostSyncAttribution output_readback(
                cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump,
                name + " non-finite forward readback");
            Check(std::isnan(actual_loss.ReadData<float>()[0]),
                  name + " forward expected NaN");
        } else {
            CheckTensor(actual_loss, expected_loss,
                        ReadTolerance(test_case), name + " forward");
        }
        CheckTensor(actual_gradient,
                    test_case.at("expected").at("prediction_gradient"),
                    ReadTolerance(test_case), name + " backward");
    }
}

void TestFocalLossEdges() {
    const auto labels = [](const std::vector<int64_t>& ids) {
        return cyxwiz::Tensor({ids.size()}, ids.data(), cyxwiz::DataType::Int64);
    };
    // Both correct-class probabilities round to 1 in Float32. The first
    // still has a representable loss and gradient, the second has zero.
    const auto confident = DeviceFloatTensor({2, 2}, {20.f, 0.f, 1000.f, -1000.f});
    const auto both_first = labels({0, 0});
    cyxwiz::FocalLoss fractional(0.25f, 0.5f, cyxwiz::Reduction::None);
    const auto losses = ReadBack(fractional.Forward(confident, both_first), "fractional focal loss");
    const auto gradients = ReadBack(fractional.Backward(confident, both_first), "fractional focal gradient");
    const double tail = std::exp(-20.0);
    const double q = tail / (1.0 + tail);
    const double nll = std::log1p(tail);
    const float expected = static_cast<float>(0.25 * std::sqrt(q) * nll);
    const float derivative = static_cast<float>(0.25 * std::sqrt(q) * (q + 0.5 * (1.0 - q) * nll));
    CheckNear(losses[0], expected, expected * 1e-4f, "focal loss retains a small probability tail");
    CheckNear(gradients[0], -derivative, derivative * 1e-4f, "focal target derivative retains the tail");
    CheckNear(gradients[1], derivative, derivative * 1e-4f, "focal other derivative retains the tail");
    Check(losses[1] == 0.f && gradients[2] == 0.f && gradients[3] == 0.f,
          "fractional focal gamma has a zero gradient at a perfect prediction");

    // The logit gap exceeds Float32, while alpha times the gap fits.
    const auto extreme = DeviceFloatTensor({2, 2}, {-3e38f, 3e38f, 3e38f, -3e38f});
    const auto extreme_losses = ReadBack(fractional.Forward(extreme, both_first), "extreme focal loss");
    const auto extreme_grad = ReadBack(fractional.Backward(extreme, both_first), "extreme focal gradient");
    CheckNear(extreme_losses[0], 1.5e38f, 1e33f, "opposite extreme logits retain a finite weighted loss");
    Check(extreme_losses[1] == 0.f && extreme_grad == std::vector<float>{-0.25f, 0.25f, 0.f, 0.f},
          "extreme focal gradients reach their finite limits");

    const auto small = DeviceFloatTensor({1, 2}, {0.f, 1.f});
    for (const int64_t bad : {int64_t{-100}, int64_t{2}, (int64_t{1} << 32) + 1}) {
        const cyxwiz::ScopedArrayFireHostSyncAttribution readback(
            cyxwiz::ArrayFireHostSyncCategory::DebugSampleDump, "focal invalid label");
        const auto invalid = labels({bad});
        const auto forward = ThrownText([&] { (void)fractional.Forward(small, invalid); });
        const auto backward = ThrownText([&] { (void)fractional.Backward(small, invalid); });
        const auto message = "target class " + std::to_string(bad) + " is outside";
        Check(forward.find(message) != std::string::npos && backward.find(message) != std::string::npos,
              "focal checks each exact Int64 label in forward and independent backward");
    }

    // A classes-squared identity for this one-row head would take 1 GiB.
    // Sample only the first and last derivatives from the device.
    constexpr int classes = 16384;
    const auto wide = DeviceFloatTensor({1, classes}, std::vector<float>(classes, 0.f));
    const int32_t last = classes - 1;
    const cyxwiz::Tensor id({1}, &last, cyxwiz::DataType::Int32);
    cyxwiz::FocalLoss uniform(0.25f, 2.f, cyxwiz::Reduction::Mean);
    const auto wide_loss = ReadBack(uniform.Forward(wide, id), "wide focal loss");
    const auto gradient = uniform.Backward(wide, id);
    const float first_grad = ReadBack(gradient.Slice(1, 0, 1), "wide focal first class")[0];
    const float last_grad = ReadBack(gradient.Slice(1, last, classes), "wide focal last class")[0];
    const double p = 1.0 / classes;
    const double weight = 0.25 * (1.0 - p) * (1.0 - p);
    const double scale = weight * (1.0 + 2.0 * p * std::log(classes) / (1.0 - p));
    CheckNear(wide_loss[0], static_cast<float>(weight * std::log(classes)), 1e-5f, "wide focal class count");
    CheckNear(first_grad, static_cast<float>(scale * p), 1e-9f, "wide focal non-target derivative");
    CheckNear(last_grad, static_cast<float>(scale * (p - 1.0)), 1e-6f, "wide focal final class derivative");
}

void TestFocalLossParity(const json& cases) {
    TestFocalLossEdges();
    const auto& matrix = cases.at("focal_loss_matrix_f32");
    Check(matrix.is_array() && !matrix.empty(),
          "Focal loss matrix fixture must be non-empty");
    for (const auto& test_case : matrix) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "pytorch_explicit_focal_loss",
              name + " operation mismatch");
        Check(test_case.value("dtype", "") == "float32" &&
                  test_case.value("target_dtype", "") == "int64",
              name + " dtype mismatch");
        const auto prediction_values =
            ReadFloatValues(test_case.at("logits"), name + " logits");
        const auto target_values =
            ReadInt64Values(test_case.at("targets"), name + " targets");
        cyxwiz::Tensor predictions(
            ReadShape(test_case.at("logits"), name),
            prediction_values.data(), cyxwiz::DataType::Float32);
        cyxwiz::Tensor targets(
            ReadShape(test_case.at("targets"), name), target_values.data(),
            cyxwiz::DataType::Int64);
        predictions = cyxwiz::Tensor::FromSemanticArray(
            predictions.GetSemanticArray(), predictions.Shape());
        targets = cyxwiz::Tensor::FromSemanticArray(
            targets.GetSemanticArray(), targets.Shape());

        cyxwiz::FocalLoss loss(
            test_case.at("alpha").get<float>(),
            test_case.at("gamma").get<float>(),
            ParseReduction(test_case.at("reduction").get<std::string>()));
        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto actual_loss = loss.Forward(predictions, targets);
        const auto actual_gradient = loss.Backward(predictions, targets);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              name + " materialized a tensor during compute");
        CheckTensor(actual_loss, test_case.at("expected").at("loss"),
                    ReadTolerance(test_case), name + " forward");
        CheckTensor(actual_gradient,
                    test_case.at("expected").at("prediction_gradient"),
                    ReadTolerance(test_case), name + " backward");
    }
}

void TestLinearForwardBackwardParity(const json& cases) {
    for (const auto& test_case :
         cases.at("linear_forward_backward_f32")) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "torch.nn.functional.linear",
              name + " Linear fixture operation mismatch");
        Check(test_case.value("dtype", "") == "float32",
              name + " Linear fixture dtype mismatch");
        Check(test_case.value("parameter_gradient_reduction", "") ==
                  "sum_over_batch",
              name + " Linear fixture gradient reduction mismatch");
        const bool use_bias = test_case.at("use_bias").get<bool>();
        const auto weight_shape =
            ReadShape(test_case.at("weight"), name + " Linear weight");
        Check(weight_shape.size() == 2,
              name + " Linear weight fixture must be rank 2");
        const auto tolerance = ReadTolerance(test_case);

        cyxwiz::LinearLayer linear(
            weight_shape[1], weight_shape[0], use_bias);
        std::map<std::string, cyxwiz::Tensor> parameters = {
            {"weight", FloatTensorFromFixture(
                           test_case.at("weight"),
                           name + " Linear weight")},
        };
        if (use_bias) {
            parameters.emplace(
                "bias", FloatTensorFromFixture(
                            test_case.at("bias"),
                            name + " Linear bias"));
        }
        linear.SetParameters(parameters);

        const auto output = linear.Forward(FloatTensorFromFixture(
            test_case.at("input"), name + " Linear input"));
        CheckTensor(output, test_case.at("expected").at("output"), tolerance,
                    name + " Linear forward output");
        const auto grad_input = linear.Backward(FloatTensorFromFixture(
            test_case.at("grad_output"), name + " Linear grad_output"));
        CheckTensor(grad_input,
                    test_case.at("expected").at("grad_input"), tolerance,
                    name + " Linear backward grad_input");

        const auto gradients = linear.GetGradients();
        CheckTensor(gradients.at("weight"),
                    test_case.at("expected").at("grad_weight"), tolerance,
                    name + " Linear backward grad_weight");
        Check(gradients.count("bias") == (use_bias ? 1U : 0U),
              name + " Linear bias-gradient ownership mismatch");
        if (use_bias) {
            CheckTensor(gradients.at("bias"),
                        test_case.at("expected").at("grad_bias"), tolerance,
                        name + " Linear backward grad_bias");
        }
    }
}

void TestDenseForwardBackwardParity(const json& cases) {
    for (const auto& test_case :
         cases.at("linear_forward_backward_f32")) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "torch.nn.functional.linear" &&
                  test_case.value("dtype", "") == "float32" &&
                  test_case.value("parameter_gradient_reduction", "") ==
                      "sum_over_batch",
              name + " Dense PyTorch fixture metadata mismatch");
        const bool use_bias = test_case.at("use_bias").get<bool>();
        const auto weight_shape =
            ReadShape(test_case.at("weight"), name + " Dense weights");
        const auto tolerance = ReadTolerance(test_case);

        cyxwiz::DenseLayer dense(
            static_cast<int>(weight_shape[1]),
            static_cast<int>(weight_shape[0]), use_bias);
        std::map<std::string, cyxwiz::Tensor> parameters = {
            {"weights", FloatTensorFromFixture(
                            test_case.at("weight"),
                            name + " Dense weights")},
        };
        if (use_bias) {
            parameters.emplace(
                "bias", FloatTensorFromFixture(
                            test_case.at("bias"), name + " Dense bias"));
        }
        dense.SetParameters(parameters);

        const auto output = dense.Forward(FloatTensorFromFixture(
            test_case.at("input"), name + " Dense input"));
        CheckTensor(output, test_case.at("expected").at("output"), tolerance,
                    name + " Dense forward output");
        const auto grad_input = dense.Backward(FloatTensorFromFixture(
            test_case.at("grad_output"), name + " Dense grad_output"));
        CheckTensor(grad_input,
                    test_case.at("expected").at("grad_input"), tolerance,
                    name + " Dense backward grad_input");

        const auto gradients = dense.GetGradients();
        CheckTensor(gradients.at("weights"),
                    test_case.at("expected").at("grad_weight"), tolerance,
                    name + " Dense backward grad_weights");
        Check(gradients.count("bias") == (use_bias ? 1U : 0U),
              name + " Dense bias-gradient ownership mismatch");
        if (use_bias) {
            CheckTensor(gradients.at("bias"),
                        test_case.at("expected").at("grad_bias"), tolerance,
                        name + " Dense backward grad_bias");
        }
    }
}

std::unique_ptr<cyxwiz::Activation> CreateFixtureActivation(
    const json& test_case) {
    const std::string name = test_case.at("name").get<std::string>();
    if (name == "relu") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::ReLU);
    }
    if (name == "leaky_relu") {
        return cyxwiz::CreateActivation(
            cyxwiz::ActivationType::LeakyReLU,
            test_case.at("parameters").at("alpha").get<float>());
    }
    if (name == "elu") {
        return cyxwiz::CreateActivation(
            cyxwiz::ActivationType::ELU,
            test_case.at("parameters").at("alpha").get<float>());
    }
    if (name == "gelu_tanh") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::GELU);
    }
    if (name == "silu") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::SiLU);
    }
    if (name == "sigmoid") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::Sigmoid);
    }
    if (name == "tanh") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::Tanh);
    }
    if (name == "mish") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::Mish);
    }
    if (name == "hardswish") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::Hardswish);
    }
    if (name == "selu") {
        return cyxwiz::CreateActivation(cyxwiz::ActivationType::SELU);
    }
    Check(false, "unknown activation fixture: " + name);
    return nullptr;
}

void TestElementwiseActivationParity(const json& cases) {
    for (const auto& test_case :
         cases.at("elementwise_activation_forward_backward_f32")) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("dtype", "") == "float32",
              name + " activation fixture dtype mismatch");
        Check(test_case.value("operation", "").rfind("torch.", 0) == 0,
              name + " activation fixture must declare a PyTorch operation");
        const auto coverage =
            test_case.at("coverage").get<std::vector<std::string>>();
        Check(coverage.size() == 4,
              name + " activation fixture coverage metadata mismatch");

        auto activation = CreateFixtureActivation(test_case);
        const auto input = FloatTensorFromFixture(
            test_case.at("input"), name + " activation input");
        const size_t host_sync_count_before =
            g_host_sync_events == nullptr ? 0 : g_host_sync_events->size();
        const auto output = activation->Forward(input);
        const auto grad_input = activation->Backward(
            FloatTensorFromFixture(test_case.at("grad_output"),
                                   name + " activation grad_output"),
            input);
        Check(g_host_sync_events == nullptr ||
                  g_host_sync_events->size() == host_sync_count_before,
              name + " activation materialized a tensor during compute");

        const auto tolerance = ReadTolerance(test_case);
        CheckTensor(output, test_case.at("expected").at("output"), tolerance,
                    name + " activation forward");
        CheckTensor(grad_input,
                    test_case.at("expected").at("grad_input"), tolerance,
                    name + " activation backward");
    }
}

void TestSoftmaxParity(const json& cases) {
    // The graph node uses the last axis. Two timesteps must never share
    // a normalizer, even for large offsets and a trailing singleton axis.
    using namespace cyxwiz;
    const float logits[] = {1000.f, 1001.f, 1002.f, -1.f, -1.f, -1.f};
    const float upstream[] = {1.f, 0.f, -1.f, -1.f, 1.f, 0.f};
    const Tensor tokens({1, 2, 3}, logits), grad({1, 2, 3}, upstream);
    SoftmaxModule op;
    Tensor output = op.Forward(tokens);
    {
        const ScopedArrayFireHostSyncAttribution readback(ArrayFireHostSyncCategory::DebugSampleDump, "Softmax output");
        const auto* y = output.ReadData<float>();
        CheckNear(y[0], 0.09003057f, 1e-6f, "per-token stable softmax");
        CheckNear(y[5], 1.f / 3.f, 1e-6f, "uniform second token");
        output.MutableData<float>()[0] = 0.f;
    }
    for (int pass = 0; pass < 2; ++pass) {
        const auto dx = op.Backward(grad);
        const ScopedArrayFireHostSyncAttribution readback(ArrayFireHostSyncCategory::DebugSampleDump, "Softmax gradient");
        CheckNear(dx.ReadData<float>()[0], 0.1418171f, 1e-6f, "repeated Softmax backward");
    }
    bool bad_input = false, stale = false;
    try { op.Forward(Tensor(tokens.Shape(), DataType::Int32)); }
    catch (const std::exception&) { bad_input = true; }
    try { op.Backward(grad); } catch (const std::exception&) { stale = true; }
    Check(bad_input && stale, "failed Softmax forward must invalidate the saved output");
    const auto one = Tensor::Ones({2, 3, 1});
    const auto single = op.Forward(one);
    const auto zero = op.Backward(one);
    Check(single.Shape() == one.Shape() && zero.Shape() == one.Shape(), "Softmax trailing singleton shape");
    {
        const ScopedArrayFireHostSyncAttribution singleton(ArrayFireHostSyncCategory::DebugSampleDump, "Softmax singleton");
        for (size_t i = 0; i < one.NumElements(); ++i) {
            CheckNear(single.ReadData<float>()[i], 1.f, 0.f, "singleton Softmax output");
            CheckNear(zero.ReadData<float>()[i], 0.f, 0.f, "singleton Softmax derivative");
        }
    }

    for (const auto& test_case : cases.at("softmax_forward_backward_f32")) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "torch.nn.functional.softmax" &&
                  test_case.value("dtype", "") == "float32",
              name + " Softmax fixture metadata mismatch");
        const int axis = test_case.at("axis").get<int>();
        const auto input = FloatTensorFromFixture(
            test_case.at("input"), name + " Softmax input");
        const auto grad_output = FloatTensorFromFixture(
            test_case.at("grad_output"), name + " Softmax grad_output");
        const auto tolerance = ReadTolerance(test_case);

        cyxwiz::SoftmaxActivation activation(axis);
        const auto activation_output = activation.Forward(input);
        cyxwiz::SoftmaxActivation backward_activation(axis);
        const auto activation_gradient =
            backward_activation.Backward(grad_output, input);
        CheckTensor(activation_output,
                    test_case.at("expected").at("output"), tolerance,
                    name + " SoftmaxActivation forward");
        CheckTensor(activation_gradient,
                    test_case.at("expected").at("grad_input"), tolerance,
                    name + " SoftmaxActivation backward");

        cyxwiz::SoftmaxModule module(axis);
        const auto module_output = module.Forward(input);
        const auto module_gradient = module.Backward(grad_output);
        CheckTensor(module_output, test_case.at("expected").at("output"),
                    tolerance, name + " SoftmaxModule forward");
        CheckTensor(module_gradient,
                    test_case.at("expected").at("grad_input"), tolerance,
                    name + " SoftmaxModule backward");
    }
}

void TestPReLUParity(const json& cases) {
    for (const auto& test_case : cases.at("prelu_forward_backward_f32")) {
        const std::string name = test_case.at("name").get<std::string>();
        Check(test_case.value("operation", "") ==
                  "torch.nn.functional.prelu" &&
                  test_case.value("dtype", "") == "float32",
              name + " PReLU fixture metadata mismatch");
        cyxwiz::PReLUActivation activation(
            test_case.at("num_parameters").get<int>());
        activation.SetAlpha(FloatTensorFromFixture(
            test_case.at("alpha"), name + " PReLU alpha"));
        const auto input = FloatTensorFromFixture(
            test_case.at("input"), name + " PReLU input");
        const auto output = activation.Forward(input);
        const auto grad_input = activation.Backward(
            FloatTensorFromFixture(test_case.at("grad_output"),
                                   name + " PReLU grad_output"),
            input);
        const auto tolerance = ReadTolerance(test_case);
        CheckTensor(output, test_case.at("expected").at("output"), tolerance,
                    name + " PReLU forward");
        CheckTensor(grad_input,
                    test_case.at("expected").at("grad_input"), tolerance,
                    name + " PReLU input gradient");
        CheckTensor(activation.GetAlphaGradient(),
                    test_case.at("expected").at("grad_alpha"), tolerance,
                    name + " PReLU alpha gradient");
    }
}

void TestLinearMultiBatchUpdateParity(const json& cases) {
    const auto& test_case = cases.at("linear_multibatch_sgd_f32");
    Check(test_case.value("operation", "") ==
              "torch.nn.Linear + torch.optim.SGD",
          "Linear multi-batch fixture operation mismatch");
    Check(test_case.value("parameter_gradient_reduction", "") ==
              "sum_over_batch",
          "Linear multi-batch gradient reduction mismatch");
    const auto tolerance = ReadTolerance(test_case);
    const auto weight_shape = ReadShape(
        test_case.at("initial").at("weight"),
        "Linear multi-batch initial weight");
    cyxwiz::LinearLayer linear(weight_shape[1], weight_shape[0], true);
    linear.SetParameters({
        {"weight", FloatTensorFromFixture(
                       test_case.at("initial").at("weight"),
                       "Linear multi-batch initial weight")},
        {"bias", FloatTensorFromFixture(
                     test_case.at("initial").at("bias"),
                     "Linear multi-batch initial bias")},
    });
    cyxwiz::SGDOptimizer optimizer(
        test_case.at("learning_rate").get<double>());

    size_t step_index = 0;
    for (const auto& step : test_case.at("steps")) {
        const std::string label =
            "Linear multi-batch step " + std::to_string(step_index + 1);
        const auto output = linear.Forward(FloatTensorFromFixture(
            step.at("input"), label + " input"));
        CheckTensor(output, step.at("expected").at("output"), tolerance,
                    label + " output");
        const auto grad_input = linear.Backward(FloatTensorFromFixture(
            step.at("grad_output"), label + " grad_output"));
        CheckTensor(grad_input, step.at("expected").at("grad_input"),
                    tolerance, label + " grad_input");
        const auto gradients = linear.GetGradients();
        CheckTensor(gradients.at("weight"),
                    step.at("expected").at("grad_weight"), tolerance,
                    label + " grad_weight");
        CheckTensor(gradients.at("bias"),
                    step.at("expected").at("grad_bias"), tolerance,
                    label + " grad_bias");

        auto parameters = linear.GetParameters();
        optimizer.Step(parameters, gradients);
        linear.SetParameters(parameters);
        CheckTensor(parameters.at("weight"),
                    step.at("expected").at("updated_weight"), tolerance,
                    label + " updated weight");
        CheckTensor(parameters.at("bias"),
                    step.at("expected").at("updated_bias"), tolerance,
                    label + " updated bias");
        ++step_index;
        Check(optimizer.GetStepCount() == static_cast<int>(step_index),
              label + " optimizer step count mismatch");
    }
}

void TestDenseMultiBatchUpdateParity(const json& cases) {
    const auto& test_case = cases.at("linear_multibatch_sgd_f32");
    Check(test_case.value("operation", "") ==
              "torch.nn.Linear + torch.optim.SGD" &&
              test_case.value("parameter_gradient_reduction", "") ==
                  "sum_over_batch",
          "Dense multi-batch PyTorch fixture metadata mismatch");
    const auto tolerance = ReadTolerance(test_case);
    const auto weight_shape = ReadShape(
        test_case.at("initial").at("weight"),
        "Dense multi-batch initial weights");
    cyxwiz::DenseLayer dense(
        static_cast<int>(weight_shape[1]),
        static_cast<int>(weight_shape[0]), true);
    dense.SetParameters({
        {"weights", FloatTensorFromFixture(
                        test_case.at("initial").at("weight"),
                        "Dense multi-batch initial weights")},
        {"bias", FloatTensorFromFixture(
                     test_case.at("initial").at("bias"),
                     "Dense multi-batch initial bias")},
    });
    cyxwiz::SGDOptimizer optimizer(
        test_case.at("learning_rate").get<double>());

    size_t step_index = 0;
    for (const auto& step : test_case.at("steps")) {
        const std::string label =
            "Dense multi-batch step " + std::to_string(step_index + 1);
        const auto output = dense.Forward(FloatTensorFromFixture(
            step.at("input"), label + " input"));
        CheckTensor(output, step.at("expected").at("output"), tolerance,
                    label + " output");
        const auto grad_input = dense.Backward(FloatTensorFromFixture(
            step.at("grad_output"), label + " grad_output"));
        CheckTensor(grad_input, step.at("expected").at("grad_input"),
                    tolerance, label + " grad_input");
        const auto gradients = dense.GetGradients();
        CheckTensor(gradients.at("weights"),
                    step.at("expected").at("grad_weight"), tolerance,
                    label + " grad_weights");
        CheckTensor(gradients.at("bias"),
                    step.at("expected").at("grad_bias"), tolerance,
                    label + " grad_bias");

        const auto dense_state = dense.GetParameters();
        std::map<std::string, cyxwiz::Tensor> parameters = {
            {"weights", dense_state.at("weights")},
            {"bias", dense_state.at("bias")},
        };
        optimizer.Step(parameters, gradients);
        dense.SetParameters(parameters);
        CheckTensor(parameters.at("weights"),
                    step.at("expected").at("updated_weight"), tolerance,
                    label + " updated weights");
        CheckTensor(parameters.at("bias"),
                    step.at("expected").at("updated_bias"), tolerance,
                    label + " updated bias");
        ++step_index;
        Check(optimizer.GetStepCount() == static_cast<int>(step_index),
              label + " optimizer step count mismatch");
    }
}

void CheckAdamFamilyState(
    const cyxwiz::OptimizerState& state,
    const std::string& parameter_name,
    const json& expected,
    const Tolerance& tolerance,
    const std::string& label,
    bool expect_mu_product) {
    CheckTensor(state.tensors.at("first_moment/" + parameter_name),
                expected.at("exp_avg"), tolerance,
                label + " first moment");
    CheckTensor(state.tensors.at("second_moment/" + parameter_name),
                expected.at("exp_avg_sq"), tolerance,
                label + " second moment");
    const auto& step_tensor =
        state.tensors.at("parameter_step/" + parameter_name);
    Check(step_tensor.GetDataType() == cyxwiz::DataType::Int32,
          label + " parameter-step dtype");
    Check(step_tensor.NumElements() == 1,
          label + " parameter-step scalar shape");
    Check(step_tensor.ReadData<int32_t>()[0] == expected.at("step").get<int>(),
          label + " per-parameter step parity");
    if (expect_mu_product) {
        const auto& mu_tensor =
            state.tensors.at("mu_product/" + parameter_name);
        Check(mu_tensor.GetDataType() == cyxwiz::DataType::Float32,
              label + " mu-product dtype");
        Check(std::abs(mu_tensor.ReadData<float>()[0] -
                       expected.at("mu_product").get<float>()) <= 2.0e-6f,
              label + " mu-product parity");
    }
}

template <typename OptimizerFactory>
void TestAdamFamilyCase(
    const json& test_case,
    const std::string& label,
    bool expect_mu_product,
    OptimizerFactory&& factory) {
    Check(test_case.value("dtype", "") == "float32",
          label + " fixture dtype mismatch");
    Check(test_case.value("zero_grad_contract", "") ==
              "clears gradients without resetting optimizer state",
          label + " zero_grad fixture contract mismatch");
    const auto initial = ReadFloatValues(
        test_case.at("initial_parameter"), label + " initial parameter");
    const auto shape = ReadShape(
        test_case.at("initial_parameter"), label + " initial parameter");
    const auto tolerance = ReadTolerance(test_case);
    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"weight", cyxwiz::Tensor(
                       shape, initial.data(), cyxwiz::DataType::Float32)},
    };
    auto optimizer = factory();
    const auto& gradients = test_case.at("gradients");
    const auto& expected_steps = test_case.at("expected_steps");
    Check(gradients.size() == expected_steps.size(),
          label + " fixture gradient/step count mismatch");
    cyxwiz::OptimizerState checkpoint;
    std::map<std::string, cyxwiz::Tensor> checkpoint_parameters;

    for (size_t index = 0; index < gradients.size(); ++index) {
        const auto values = ReadFloatValues(
            gradients.at(index), label + " gradient");
        const std::map<std::string, cyxwiz::Tensor> step_gradients = {
            {"weight", cyxwiz::Tensor(
                           ReadShape(gradients.at(index), label + " gradient"),
                           values.data(), cyxwiz::DataType::Float32)},
        };
        optimizer->ZeroGrad();
        optimizer->Step(parameters, step_gradients);
        const auto& expected = expected_steps.at(index);
        CheckTensor(parameters.at("weight"), expected.at("parameter"),
                    tolerance, label + " multi-step parameter");
        cyxwiz::OptimizerState state;
        std::string error;
        Check(optimizer->ExportState(state, error),
              label + " state export failed: " + error);
        Check(state.step_count == static_cast<int>(index + 1),
              label + " global update-count parity");
        CheckAdamFamilyState(state, "weight", expected.at("state"),
                             tolerance, label, expect_mu_product);
        if (index + 2 == gradients.size()) {
            checkpoint = state;
            checkpoint_parameters = parameters;
        }
    }

    auto resumed = factory();
    resumed->SetLearningRate(0.123);
    std::string error;
    Check(resumed->ImportState(checkpoint, error),
          label + " state import failed: " + error);
    Check(resumed->GetLearningRate() == checkpoint.learning_rate,
          label + " state import did not restore learning rate");
    const size_t final_index = gradients.size() - 1;
    const auto final_values = ReadFloatValues(
        gradients.at(final_index), label + " resumed gradient");
    const std::map<std::string, cyxwiz::Tensor> final_gradients = {
        {"weight", cyxwiz::Tensor(
                       ReadShape(gradients.at(final_index),
                                 label + " resumed gradient"),
                       final_values.data(), cyxwiz::DataType::Float32)},
    };
    resumed->ZeroGrad();
    resumed->Step(checkpoint_parameters, final_gradients);
    CheckTensor(checkpoint_parameters.at("weight"),
                expected_steps.at(final_index).at("parameter"),
                tolerance, label + " resumed parameter");
    cyxwiz::OptimizerState resumed_state;
    Check(resumed->ExportState(resumed_state, error),
          label + " resumed state export failed: " + error);
    CheckAdamFamilyState(
        resumed_state, "weight",
        expected_steps.at(final_index).at("state"), tolerance,
        label + " resumed", expect_mu_product);

    const auto& sparse = test_case.at("missing_gradient_case");
    const auto initial_b = ReadFloatValues(
        sparse.at("initial_b"), label + " sparse initial b");
    std::map<std::string, cyxwiz::Tensor> sparse_parameters = {
        {"a", cyxwiz::Tensor(
                  shape, initial.data(), cyxwiz::DataType::Float32)},
        {"b", cyxwiz::Tensor(
                  shape, initial_b.data(), cyxwiz::DataType::Float32)},
    };
    auto sparse_optimizer = factory();
    const auto first_gradient = ReadFloatValues(
        gradients.at(0), label + " sparse first gradient");
    sparse_optimizer->Step(
        sparse_parameters,
        {{"a", cyxwiz::Tensor(
                   shape, first_gradient.data(), cyxwiz::DataType::Float32)}});
    CheckTensor(sparse_parameters.at("b"),
                sparse.at("b_after_missing_gradient"), tolerance,
                label + " missing-gradient parameter preservation");

    const auto second_gradient = ReadFloatValues(
        gradients.at(1), label + " sparse second gradient");
    const auto third_gradient = ReadFloatValues(
        gradients.at(2), label + " sparse third gradient");
    sparse_optimizer->ZeroGrad();
    sparse_optimizer->Step(
        sparse_parameters,
        {{"a", cyxwiz::Tensor(
                   shape, second_gradient.data(), cyxwiz::DataType::Float32)},
         {"b", cyxwiz::Tensor(
                   shape, third_gradient.data(), cyxwiz::DataType::Float32)}});
    CheckTensor(sparse_parameters.at("a"), sparse.at("final_a"),
                tolerance, label + " sparse parameter a");
    CheckTensor(sparse_parameters.at("b"), sparse.at("final_b"),
                tolerance, label + " sparse parameter b");
    cyxwiz::OptimizerState sparse_state;
    Check(sparse_optimizer->ExportState(sparse_state, error),
          label + " sparse state export failed: " + error);
    CheckAdamFamilyState(sparse_state, "a", sparse.at("state_a"),
                         tolerance, label + " sparse a", expect_mu_product);
    CheckAdamFamilyState(sparse_state, "b", sparse.at("state_b"),
                         tolerance, label + " sparse b", expect_mu_product);
}

void TestAdamFamilyMultiStepParity(const json& cases) {
    const auto& family = cases.at("adam_family_multistep_f32");

    const auto& adam = family.at("adam");
    Check(adam.value("operation", "") == "torch.optim.Adam",
          "Adam fixture operation mismatch");
    const auto& adam_hyper = adam.at("hyperparameters");
    TestAdamFamilyCase(
        adam, "Adam", false,
        [&adam_hyper]() {
            return std::make_unique<cyxwiz::AdamOptimizer>(
                adam_hyper.at("learning_rate").get<double>(),
                adam_hyper.at("beta1").get<double>(),
                adam_hyper.at("beta2").get<double>(),
                adam_hyper.at("epsilon").get<double>());
        });

    const auto& adamw = family.at("adamw");
    Check(adamw.value("operation", "") == "torch.optim.AdamW",
          "AdamW fixture operation mismatch");
    const auto& adamw_hyper = adamw.at("hyperparameters");
    TestAdamFamilyCase(
        adamw, "AdamW", false,
        [&adamw_hyper]() {
            return std::make_unique<cyxwiz::AdamWOptimizer>(
                adamw_hyper.at("learning_rate").get<double>(),
                adamw_hyper.at("beta1").get<double>(),
                adamw_hyper.at("beta2").get<double>(),
                adamw_hyper.at("epsilon").get<double>(),
                adamw_hyper.at("weight_decay").get<double>());
        });

    const auto& nadam = family.at("nadam");
    Check(nadam.value("operation", "") == "torch.optim.NAdam",
          "NAdam fixture operation mismatch");
    Check(nadam.at("hyperparameters").at("momentum_decay").get<double>() ==
              0.004,
          "NAdam fixture momentum-decay contract mismatch");
    const auto& nadam_hyper = nadam.at("hyperparameters");
    TestAdamFamilyCase(
        nadam, "NAdam", true,
        [&nadam_hyper]() {
            return std::make_unique<cyxwiz::NAdamOptimizer>(
                nadam_hyper.at("learning_rate").get<double>(),
                nadam_hyper.at("beta1").get<double>(),
                nadam_hyper.at("beta2").get<double>(),
                nadam_hyper.at("epsilon").get<double>());
        });
}

void TestSGDMomentumMultiStepParity(const json& cases) {
    const auto& test_case = cases.at("sgd_momentum_multistep_f32");
    Check(test_case.value("operation", "") == "torch.optim.SGD",
          "SGD fixture operation mismatch");
    Check(test_case.value("dtype", "") == "float32",
          "SGD fixture dtype mismatch");
    const auto& hyperparameters = test_case.at("hyperparameters");
    const double lr = hyperparameters.at("learning_rate").get<double>();
    const double momentum = hyperparameters.at("momentum").get<double>();
    const auto initial = ReadFloatValues(
        test_case.at("initial_parameter"), "SGD initial parameter");
    const auto parameter_shape = ReadShape(
        test_case.at("initial_parameter"), "SGD initial parameter");
    const auto& gradients = test_case.at("gradients");
    const auto& expected_steps = test_case.at("expected_steps");
    Check(gradients.size() == expected_steps.size(),
          "SGD fixture gradient/step count mismatch");

    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"weight", cyxwiz::Tensor(parameter_shape, initial.data(),
                                  cyxwiz::DataType::Float32)},
    };
    cyxwiz::SGDOptimizer optimizer(lr, momentum);
    for (size_t index = 0; index < gradients.size(); ++index) {
        const auto gradient_values = ReadFloatValues(
            gradients.at(index), "SGD gradient");
        const std::map<std::string, cyxwiz::Tensor> step_gradients = {
            {"weight", cyxwiz::Tensor(
                           ReadShape(gradients.at(index), "SGD gradient"),
                           gradient_values.data(), cyxwiz::DataType::Float32)},
        };
        optimizer.Step(parameters, step_gradients);

        const auto& expected = expected_steps.at(index);
        Check(optimizer.GetStepCount() ==
                  expected.at("step_count").get<int>(),
              "SGD PyTorch step-count parity");
        CheckTensor(parameters.at("weight"), expected.at("parameter"),
                    ReadTolerance(test_case),
                    "SGD multi-step parameter");

        cyxwiz::OptimizerState state;
        std::string error;
        Check(optimizer.ExportState(state, error),
              "SGD state export failed: " + error);
        Check(error.empty(), "SGD state export returned an error");
        Check(state.step_count == optimizer.GetStepCount(),
              "SGD exported step count mismatch");
        Check(state.tensors.count("velocity/weight") == 1,
              "SGD momentum state is missing velocity/weight");
        CheckTensor(state.tensors.at("velocity/weight"),
                    expected.at("momentum_buffer"),
                    ReadTolerance(test_case),
                    "SGD PyTorch momentum-buffer parity");
    }
}

template <typename OptimizerFactory>
void TestAdaptiveOptimizerCase(
    const json& test_case,
    const std::string& label,
    OptimizerFactory&& factory,
    const std::vector<std::pair<std::string, std::string>>& state_mapping) {
    Check(test_case.value("dtype", "") == "float32",
          label + " fixture dtype mismatch");
    Check(test_case.value("zero_grad_contract", "") ==
              "clears gradients without resetting optimizer state",
          label + " zero_grad fixture contract mismatch");
    const auto initial = ReadFloatValues(
        test_case.at("initial_parameter"), label + " initial parameter");
    const auto parameter_shape = ReadShape(
        test_case.at("initial_parameter"), label + " initial parameter");
    const auto& gradients = test_case.at("gradients");
    const auto& expected_steps = test_case.at("expected_steps");
    Check(gradients.size() == expected_steps.size(),
          label + " fixture gradient/step count mismatch");

    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"weight", cyxwiz::Tensor(parameter_shape, initial.data(),
                                  cyxwiz::DataType::Float32)},
    };
    auto optimizer = factory();
    cyxwiz::OptimizerState checkpoint;
    std::map<std::string, cyxwiz::Tensor> checkpoint_parameters;

    for (size_t index = 0; index < gradients.size(); ++index) {
        const auto gradient_values = ReadFloatValues(
            gradients.at(index), label + " gradient");
        const std::map<std::string, cyxwiz::Tensor> step_gradients = {
            {"weight", cyxwiz::Tensor(
                           ReadShape(gradients.at(index), label + " gradient"),
                           gradient_values.data(), cyxwiz::DataType::Float32)},
        };
        optimizer->ZeroGrad();
        optimizer->Step(parameters, step_gradients);

        const auto& expected = expected_steps.at(index);
        Check(optimizer->GetStepCount() ==
                  expected.at("step_count").get<int>(),
              label + " PyTorch step-count parity");
        CheckTensor(parameters.at("weight"), expected.at("parameter"),
                    ReadTolerance(test_case),
                    label + " multi-step parameter");

        cyxwiz::OptimizerState state;
        std::string error;
        Check(optimizer->ExportState(state, error),
              label + " state export failed: " + error);
        Check(error.empty(), label + " state export returned an error");
        Check(state.step_count == optimizer->GetStepCount(),
              label + " exported step count mismatch");
        for (const auto& [cyxwiz_name, pytorch_name] : state_mapping) {
            Check(state.tensors.count(cyxwiz_name) == 1,
                  label + " state is missing " + cyxwiz_name);
            CheckTensor(state.tensors.at(cyxwiz_name),
                        expected.at("state").at(pytorch_name),
                        ReadTolerance(test_case),
                        label + " state parity for " + pytorch_name);
        }
        if (index + 2 == gradients.size()) {
            checkpoint = state;
            checkpoint_parameters = parameters;
        }
    }

    auto resumed = factory();
    std::string error;
    Check(resumed->ImportState(checkpoint, error),
          label + " state import failed: " + error);
    Check(error.empty(), label + " state import returned an error");
    const size_t final_index = gradients.size() - 1;
    const auto final_gradient_values = ReadFloatValues(
        gradients.at(final_index), label + " resumed gradient");
    const std::map<std::string, cyxwiz::Tensor> final_gradients = {
        {"weight", cyxwiz::Tensor(
                       ReadShape(
                           gradients.at(final_index), label + " resumed gradient"),
                       final_gradient_values.data(), cyxwiz::DataType::Float32)},
    };
    resumed->ZeroGrad();
    resumed->Step(checkpoint_parameters, final_gradients);
    CheckTensor(checkpoint_parameters.at("weight"),
                expected_steps.at(final_index).at("parameter"),
                ReadTolerance(test_case),
                label + " resumed parameter");
    Check(resumed->GetStepCount() == optimizer->GetStepCount(),
          label + " resumed step count mismatch");
    cyxwiz::OptimizerState resumed_state;
    Check(resumed->ExportState(resumed_state, error),
          label + " resumed state export failed: " + error);
    for (const auto& [cyxwiz_name, pytorch_name] : state_mapping) {
        Check(resumed_state.tensors.count(cyxwiz_name) == 1,
              label + " resumed state is missing " + cyxwiz_name);
        CheckTensor(resumed_state.tensors.at(cyxwiz_name),
                    expected_steps.at(final_index).at("state").at(pytorch_name),
                    ReadTolerance(test_case),
                    label + " resumed state parity for " + pytorch_name);
    }
}

void TestAdaptiveOptimizerMultiStepParity(const json& cases) {
    const auto& adaptive = cases.at("adaptive_optimizer_multistep_f32");

    const auto& rmsprop = adaptive.at("rmsprop");
    Check(rmsprop.value("operation", "") == "torch.optim.RMSprop",
          "RMSprop fixture operation mismatch");
    const auto& rmsprop_hyper = rmsprop.at("hyperparameters");
    TestAdaptiveOptimizerCase(
        rmsprop,
        "RMSprop",
        [&rmsprop_hyper]() {
            return std::make_unique<cyxwiz::RMSpropOptimizer>(
                rmsprop_hyper.at("learning_rate").get<double>(),
                rmsprop_hyper.at("alpha").get<double>(),
                rmsprop_hyper.at("epsilon").get<double>(),
                rmsprop_hyper.at("momentum").get<double>());
        },
        {{"square_average/weight", "square_avg"},
         {"momentum_buffer/weight", "momentum_buffer"}});

    const auto& adagrad = adaptive.at("adagrad");
    Check(adagrad.value("operation", "") == "torch.optim.Adagrad",
          "AdaGrad fixture operation mismatch");
    const auto& adagrad_hyper = adagrad.at("hyperparameters");
    TestAdaptiveOptimizerCase(
        adagrad,
        "AdaGrad",
        [&adagrad_hyper]() {
            return std::make_unique<cyxwiz::AdaGradOptimizer>(
                adagrad_hyper.at("learning_rate").get<double>(),
                adagrad_hyper.at("epsilon").get<double>());
        },
        {{"sum/weight", "sum"}});

    const auto& adadelta = adaptive.at("adadelta");
    Check(adadelta.value("operation", "") == "torch.optim.Adadelta",
          "Adadelta fixture operation mismatch");
    const auto& adadelta_hyper = adadelta.at("hyperparameters");
    TestAdaptiveOptimizerCase(
        adadelta,
        "Adadelta",
        [&adadelta_hyper]() {
            auto optimizer = std::make_unique<cyxwiz::AdadeltaOptimizer>(
                adadelta_hyper.at("rho").get<double>(),
                adadelta_hyper.at("epsilon").get<double>());
            optimizer->SetLearningRate(
                adadelta_hyper.at("learning_rate").get<double>());
            return optimizer;
        },
        {{"square_average/weight", "square_avg"},
         {"accumulated_delta/weight", "acc_delta"}});
}

void TestLambMultiStepParity(const json& cases) {
    const auto& test_case = cases.at("lamb_multistep_f32");
    Check(test_case.value("operation", "") ==
              "independent PyTorch tensor LAMB equation",
          "LAMB fixture operation mismatch");
    Check(test_case.value("dtype", "") == "float32",
          "LAMB fixture dtype mismatch");
    Check(test_case.value("zero_grad_contract", "") ==
              "clears gradients without resetting optimizer state",
          "LAMB zero_grad fixture contract mismatch");
    const auto& lamb_hyper = test_case.at("hyperparameters");
    const auto tolerance = ReadTolerance(test_case);
    const auto make_optimizer = [&lamb_hyper]() {
        return std::make_unique<cyxwiz::LAMBOptimizer>(
            lamb_hyper.at("learning_rate").get<double>(),
            lamb_hyper.at("beta1").get<double>(),
            lamb_hyper.at("beta2").get<double>(),
            lamb_hyper.at("epsilon").get<double>(),
            lamb_hyper.at("weight_decay").get<double>());
    };

    const auto initial = ReadFloatValues(
        test_case.at("initial_parameter"), "LAMB initial parameter");
    const auto shape = ReadShape(
        test_case.at("initial_parameter"), "LAMB initial parameter");
    std::map<std::string, cyxwiz::Tensor> parameters = {
        {"weight", cyxwiz::Tensor(
                       shape, initial.data(), cyxwiz::DataType::Float32)},
    };
    auto optimizer = make_optimizer();
    const auto& gradients = test_case.at("gradients");
    const auto& expected_steps = test_case.at("expected_steps");
    Check(gradients.size() == expected_steps.size(),
          "LAMB fixture gradient/step count mismatch");
    cyxwiz::OptimizerState checkpoint;
    std::map<std::string, cyxwiz::Tensor> checkpoint_parameters;

    for (size_t index = 0; index < gradients.size(); ++index) {
        const auto values = ReadFloatValues(
            gradients.at(index), "LAMB gradient");
        const std::map<std::string, cyxwiz::Tensor> step_gradients = {
            {"weight", cyxwiz::Tensor(
                           ReadShape(gradients.at(index), "LAMB gradient"),
                           values.data(), cyxwiz::DataType::Float32)},
        };
        optimizer->ZeroGrad();
        optimizer->Step(parameters, step_gradients);
        const auto& expected = expected_steps.at(index);
        Check(optimizer->GetStepCount() ==
                  expected.at("step_count").get<int>(),
              "LAMB step-count parity");
        CheckTensor(parameters.at("weight"), expected.at("parameter"),
                    tolerance, "LAMB multi-step parameter");

        cyxwiz::OptimizerState state;
        std::string error;
        Check(optimizer->ExportState(state, error),
              "LAMB state export failed: " + error);
        CheckTensor(state.tensors.at("first_moment/weight"),
                    expected.at("first_moment"), tolerance,
                    "LAMB first-moment parity");
        CheckTensor(state.tensors.at("second_moment/weight"),
                    expected.at("second_moment"), tolerance,
                    "LAMB second-moment parity");
        if (index + 2 == gradients.size()) {
            checkpoint = state;
            checkpoint_parameters = parameters;
        }
    }

    auto resumed = make_optimizer();
    resumed->SetLearningRate(0.123);
    std::string error;
    Check(resumed->ImportState(checkpoint, error),
          "LAMB state import failed: " + error);
    Check(resumed->GetLearningRate() == checkpoint.learning_rate,
          "LAMB state import did not restore learning rate");
    const size_t final_index = gradients.size() - 1;
    const auto final_values = ReadFloatValues(
        gradients.at(final_index), "LAMB resumed gradient");
    const std::map<std::string, cyxwiz::Tensor> final_gradients = {
        {"weight", cyxwiz::Tensor(
                       ReadShape(gradients.at(final_index),
                                 "LAMB resumed gradient"),
                       final_values.data(), cyxwiz::DataType::Float32)},
    };
    resumed->ZeroGrad();
    resumed->Step(checkpoint_parameters, final_gradients);
    CheckTensor(checkpoint_parameters.at("weight"),
                expected_steps.at(final_index).at("parameter"),
                tolerance, "LAMB resumed parameter");
    cyxwiz::OptimizerState resumed_state;
    Check(resumed->ExportState(resumed_state, error),
          "LAMB resumed state export failed: " + error);
    CheckTensor(resumed_state.tensors.at("first_moment/weight"),
                expected_steps.at(final_index).at("first_moment"),
                tolerance, "LAMB resumed first moment");
    CheckTensor(resumed_state.tensors.at("second_moment/weight"),
                expected_steps.at(final_index).at("second_moment"),
                tolerance, "LAMB resumed second moment");

    for (const auto& [edge_name, edge] :
         test_case.at("zero_norm_edges").items()) {
        Check(edge.at("expected_trust_ratio").get<double>() == 1.0,
              "LAMB " + edge_name + " fixture trust-ratio edge mismatch");
        const auto edge_initial = ReadFloatValues(
            edge.at("initial_parameter"), "LAMB " + edge_name + " initial");
        const auto edge_gradient = ReadFloatValues(
            edge.at("gradient"), "LAMB " + edge_name + " gradient");
        const auto edge_shape = ReadShape(
            edge.at("initial_parameter"), "LAMB " + edge_name + " initial");
        std::map<std::string, cyxwiz::Tensor> edge_parameters = {
            {"weight", cyxwiz::Tensor(
                           edge_shape, edge_initial.data(),
                           cyxwiz::DataType::Float32)},
        };
        const std::map<std::string, cyxwiz::Tensor> edge_gradients = {
            {"weight", cyxwiz::Tensor(
                           edge_shape, edge_gradient.data(),
                           cyxwiz::DataType::Float32)},
        };
        cyxwiz::LAMBOptimizer edge_optimizer(
            lamb_hyper.at("learning_rate").get<double>(),
            lamb_hyper.at("beta1").get<double>(),
            lamb_hyper.at("beta2").get<double>(),
            lamb_hyper.at("epsilon").get<double>(),
            edge.at("weight_decay").get<double>());
        edge_optimizer.Step(edge_parameters, edge_gradients);
        CheckTensor(edge_parameters.at("weight"),
                    edge.at("expected_parameter"), tolerance,
                    "LAMB " + edge_name + " parameter");
        cyxwiz::OptimizerState edge_state;
        Check(edge_optimizer.ExportState(edge_state, error),
              "LAMB " + edge_name + " state export failed: " + error);
        CheckTensor(edge_state.tensors.at("first_moment/weight"),
                    edge.at("expected_first_moment"), tolerance,
                    "LAMB " + edge_name + " first moment");
        CheckTensor(edge_state.tensors.at("second_moment/weight"),
                    edge.at("expected_second_moment"), tolerance,
                    "LAMB " + edge_name + " second moment");
    }
}

void TestOptimizerMultiStepParity(const json& cases) {
    TestAdamFamilyMultiStepParity(cases);
    TestSGDMomentumMultiStepParity(cases);
    TestAdaptiveOptimizerMultiStepParity(cases);
    TestLambMultiStepParity(cases);
}

void TestArrayFireCpuTrainingCoreTruth(const json& cases) {
    const bool initialized_here = !cyxwiz::IsInitialized();
    if (initialized_here) {
        Check(cyxwiz::Initialize(), "CyxWiz backend initialization failed");
    }

    cyxwiz::Device cpu(cyxwiz::DeviceType::CPU, 0);
    const auto activation = cpu.ActivateExact(true);
    Check(activation.success,
          "ArrayFire CPU activation failed: " + activation.message);
    Check(activation.execution_validated,
          "ArrayFire CPU activation did not validate execution");
    std::printf("device: cpu %d (training-core truth)\n", activation.effective_device_id);
    std::fflush(stdout);
    Check(activation.requested_type == cyxwiz::DeviceType::CPU &&
              activation.effective_type == cyxwiz::DeviceType::CPU &&
              activation.requested_device_id == 0 &&
              activation.effective_device_id == 0,
          "ArrayFire CPU requested/effective identity mismatch");
    Check(cyxwiz::CurrentArrayFireBackendName() == "cpu",
          "training-core truth test must execute on ArrayFire CPU");

    auto context = cyxwiz::CaptureCurrentExecutionDeviceContext(
        cyxwiz::ExecutionPolicy::Strict);
    context.execution_validated = activation.execution_validated;
    Check(context.valid && context.platform == "arrayfire",
          "execution context must report a valid ArrayFire platform");
    Check(context.requested_backend == "arrayfire_cpu" &&
              context.effective_backend == "arrayfire_cpu" &&
              context.requested_device_id == 0 &&
              context.effective_device_id == 0,
          "execution context must preserve exact ArrayFire CPU identity");
    Check(!context.selection_fallback_applied,
          "exact ArrayFire CPU activation must not report selection fallback");

    std::vector<cyxwiz::ArrayFireHostSyncEvent> host_sync_events;
    g_host_sync_events = &host_sync_events;
    {
        const cyxwiz::ScopedArrayFireHostSyncObserver host_sync_observer(
            &RecordHostSyncEvent);
        const cyxwiz::ScopedActiveExecutionDeviceContext active_run;
        const cyxwiz::ScopedExecutionDeviceContext bound_context(context);

        Check(cyxwiz::CurrentExecutionDeviceContext() == &context,
              "one immutable execution context must be bound before compute");

        TestRegressionLossParity(cases);
        TestMaskedRegressionLossParity(cases);
        TestMaskedRegressionLossLengths();
        TestProbabilityLossParity(cases);
        TestOverlapLossParity(cases);
        TestMetricLearningLossParity(cases);
        TestMetricLearningMetricParity(cases);
        TestOverlapLinearMultiBatchUpdateParity(cases);
        TestCrossEntropyParity(cases);
        TestCrossEntropyMatrixParity(cases);
        TestNLLLossParity(cases);
        TestFocalLossParity(cases);
        TestElementwiseActivationParity(cases);
        TestSoftmaxParity(cases);
        TestPReLUParity(cases);
        TestLinearForwardBackwardParity(cases);
        TestLinearMultiBatchUpdateParity(cases);
        TestDenseForwardBackwardParity(cases);
        TestDenseMultiBatchUpdateParity(cases);
        TestOptimizerMultiStepParity(cases);
    }
    g_host_sync_events = nullptr;

    for (const auto& event : host_sync_events) {
        Check(event.selected_backend == "cpu",
              "host-sync evidence must retain ArrayFire CPU identity");
        Check(event.attribution_category == "debug_sample_dump" ||
                  IsDeclaredMetricReadback(event),
              "training-core compute performed an undeclared host sync: " +
                  event.attribution_category + " operation=" +
                  event.operation_name);
        Check(event.bytes <= 4096,
              "truth-test output readback must remain bounded");
    }

    if (initialized_here) {
        cyxwiz::Shutdown();
    }
}

// Every selectable CUDA / OpenCL route, or only `requested` (any accelerator
// type, oneAPI included) when CYXWIZ_TEST_ARRAYFIRE_BACKEND names one: then
// that route must exist.
void TestInstalledAcceleratorTrainingCoreTruth(
    const json& cases, const std::optional<cyxwiz::test::RequestedTestDevice>& requested) {
    const bool initialized_here = !cyxwiz::IsInitialized();
    if (initialized_here) {
        Check(cyxwiz::Initialize(), "CyxWiz backend initialization failed");
    }

    size_t exercised_routes = 0;
    for (const auto& device : cyxwiz::Device::GetAvailableDevices()) {
        if (!device.device_selectable) continue;
        if (requested) {
            if (device.type != requested->type || device.device_id != requested->id) continue;
        } else if (device.type != cyxwiz::DeviceType::CUDA &&
                   device.type != cyxwiz::DeviceType::OPENCL) {
            continue;
        }

        const auto activation =
            cyxwiz::Device(device.type, device.device_id).ActivateExact(true);
        const std::string route = device.name + " device=" +
            std::to_string(device.device_id);
        std::printf("device: %s %d (training-core truth, %s)\n", cyxwiz::CurrentArrayFireBackendName().c_str(),
                    activation.effective_device_id, device.name.c_str());
        std::fflush(stdout);
        Check(activation.success,
              "accelerator training-core activation failed for " + route +
                  ": " + activation.message);
        Check(activation.execution_validated &&
                  activation.effective_type == device.type &&
                  activation.effective_device_id == device.device_id,
              "accelerator training-core activation changed exact route for " +
                  route);

        const std::string backend = cyxwiz::CurrentArrayFireBackendName();
        auto context = cyxwiz::CaptureCurrentExecutionDeviceContext(
            cyxwiz::ExecutionPolicy::Strict);
        context.execution_validated = activation.execution_validated;
        Check(context.valid && context.platform == "arrayfire" &&
                  context.requested_backend == context.effective_backend &&
                  context.requested_device_id == device.device_id &&
                  context.effective_device_id == device.device_id &&
                  !context.selection_fallback_applied,
              "accelerator training-core context lost exact route identity for " +
                  route);

        std::vector<cyxwiz::ArrayFireHostSyncEvent> host_sync_events;
        g_host_sync_events = &host_sync_events;
        {
            const cyxwiz::ScopedArrayFireHostSyncObserver host_sync_observer(
                &RecordHostSyncEvent);
            const cyxwiz::ScopedActiveExecutionDeviceContext active_run;
            const cyxwiz::ScopedExecutionDeviceContext bound_context(context);
            TestRegressionLossParity(cases);
            TestMaskedRegressionLossParity(cases);
            TestMaskedRegressionLossLengths();
            TestProbabilityLossParity(cases);
            TestOverlapLossParity(cases);
            TestMetricLearningLossParity(cases);
            TestMetricLearningMetricParity(cases);
            TestOverlapLinearMultiBatchUpdateParity(cases);
            TestCrossEntropyParity(cases);
            TestCrossEntropyMatrixParity(cases);
            TestNLLLossParity(cases);
            TestFocalLossParity(cases);
            TestElementwiseActivationParity(cases);
            TestSoftmaxParity(cases);
            TestPReLUParity(cases);
            TestLinearForwardBackwardParity(cases);
            TestLinearMultiBatchUpdateParity(cases);
            TestDenseForwardBackwardParity(cases);
            TestDenseMultiBatchUpdateParity(cases);
            TestOptimizerMultiStepParity(cases);
        }
        g_host_sync_events = nullptr;

        for (const auto& event : host_sync_events) {
            Check(event.selected_backend == backend,
                  "accelerator training-core readback lost backend identity for " +
                      route);
            Check((event.attribution_category == "debug_sample_dump" &&
                       event.bytes <= 4096) ||
                      IsDeclaredMetricReadback(event) || IsClassValidationScalar(event),
                  "accelerator training-core performed an undeclared host sync for " +
                      route + ": " + event.attribution_category +
                      " operation=" + event.operation_name);
        }
        ++exercised_routes;
    }

    if (requested) {
        Check(exercised_routes == 1, "the requested device " + requested->name + " " +
                                         std::to_string(requested->id) + " is not a selectable route here");
    } else if (exercised_routes == 0) {
        std::cout << "SKIP: no selectable CUDA/OpenCL training-core route\n";
    }
    const auto cpu_restore =
        cyxwiz::Device(cyxwiz::DeviceType::CPU, 0).ActivateExact(true);
    Check(cpu_restore.success,
          "failed to restore ArrayFire CPU after training-core route matrix");
    if (initialized_here) {
        cyxwiz::Shutdown();
    }
}

} // namespace

int main(int argc, char** argv) {
    // This test goes over its devices itself: CPU, then every CUDA / OpenCL
    // route; only the requested one when CYXWIZ_TEST_ARRAYFIRE_BACKEND is set.
    cyxwiz::test::PrintOracleHeader("test_computation_truth_tfidf_loss");
    std::optional<cyxwiz::test::RequestedTestDevice> requested;
    if (!cyxwiz::test::ReadRequestedTestDevice(requested)) return 1;
    const auto fixture = LoadTrainingCoreFixture(
        argc > 0 ? fs::path(argv[0]) : fs::path{}, argc > 1 ? argv[1] : nullptr);
    const auto& cases = fixture.at("cases");
    TestMaterializationMemoryGuardThresholds();
    TestTFIDFBlocksBeforeAllocationHeavyWork();
    TestBoundedTFIDFMaterialization();
    TestTFIDFNGramMaterialization();
    const bool cpu_asked = !requested || requested->type == cyxwiz::DeviceType::CPU;
    if (cpu_asked) TestArrayFireCpuTrainingCoreTruth(cases);
    if (!requested || !cpu_asked) TestInstalledAcceleratorTrainingCoreTruth(cases, requested);
    std::cout << "Computation truth TF-IDF + training-core checks passed\n";
    return 0;
}
