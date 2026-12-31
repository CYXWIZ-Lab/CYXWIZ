#include "core/arrow_dataset.h"
#include "core/data_budget.h"
#include "core/duckdb_connector.h"
#include "core/data_registry.h"
#include "core/parquet_backed_dataset.h"
#include "core/pipeline_executor.h"
#include "core/dataset_lineage.h"
#include "core/sha256_digest.h"
#include "core/pipeline_execution_task.h"
#include "core/async_task_manager.h"
#include "core/csv_ingestion_options.h"
#include "core/data_input_formats.h"
#include "core/plain_text_source.h"
#include "core/pipeline_runtime_capabilities.h"
#include "core/project_data_path.h"
#include "core/preparation_recipe.h"
#include "core/sql_step_contract.h"
#include "core/sql_step_presentation.h"
#include "core/guided_sql.h"
#include "core/sql_plan.h"
#include "core/sql_transform.h"
#include "core/sql_preview_worker.h"
#include "core/filter_condition.h"
#include "core/dataset_profiler.h"
#include "core/explore_presentation.h"
#include "core/plot/node_result_plan.h"
#include "core/graph_document.h"
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include <thread>

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <map>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#include <thread>

void CheckOrderedTextAggregation();

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void CheckAsyncTaskProgressContract() {
    cyxwiz::LambdaTask task(
        "progress contract", [](cyxwiz::LambdaTask&) {});
    task.ReportProgress(0.4f, "phase one");
    Check(std::abs(task.GetProgress() - 0.4f) < 1e-6f,
          "task progress should preserve a valid fraction");
    task.ReportProgress(0.2f, "nested phase restart");
    Check(std::abs(task.GetProgress() - 0.4f) < 1e-6f,
          "task progress should not move backwards");
    task.ReportProgress(std::numeric_limits<float>::quiet_NaN(),
                        "invalid producer value");
    Check(std::abs(task.GetProgress() - 0.4f) < 1e-6f,
          "task progress should ignore non-finite values");
    task.ReportProgress(2.0f, "over-complete producer value");
    Check(task.GetProgress() == 1.0f,
          "task progress should clamp values above one");
}

std::shared_ptr<cyxwiz::AsyncTask> WaitForTaskTerminalState(
    uint64_t task_id) {
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        auto task = cyxwiz::AsyncTaskManager::Instance().GetTask(task_id);
        if (task && task->GetState() != cyxwiz::TaskState::Pending &&
            task->GetState() != cyxwiz::TaskState::Running) {
            return task;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return cyxwiz::AsyncTaskManager::Instance().GetTask(task_id);
}

void CheckAsyncTaskTerminalContract() {
    auto& manager = cyxwiz::AsyncTaskManager::Instance();
    manager.Initialize(1);

    const uint64_t completed_id = manager.RunAsync(
        "early-stop terminal contract",
        [](cyxwiz::LambdaTask& task) {
            task.MarkCompleted(
                "Early stopped after 2/5 executed epochs",
                "early_stopped");
        });
    const auto completed = WaitForTaskTerminalState(completed_id);
    Check(completed && completed->GetState() == cyxwiz::TaskState::Completed,
          "explicit early-stop task outcome should remain completed");
    Check(completed->GetStatusMessage() ==
              "Early stopped after 2/5 executed epochs",
          "automatic completion must not overwrite explicit terminal truth");

    const uint64_t cancelled_id = manager.RunAsync(
        "cancel terminal contract",
        [](cyxwiz::LambdaTask& task) {
            task.MarkCancelled("Cancelled after 0/3 executed epochs");
        });
    const auto cancelled = WaitForTaskTerminalState(cancelled_id);
    Check(cancelled && cancelled->GetState() == cyxwiz::TaskState::Cancelled,
          "explicit cancellation should retain the cancelled task state");
    Check(cancelled->GetStatusMessage() ==
              "Cancelled after 0/3 executed epochs",
          "cancelled task should retain its lifecycle detail");

    const uint64_t failed_id = manager.RunAsync(
        "failure terminal contract",
        [](cyxwiz::LambdaTask& task) {
            task.MarkFailed("failed after 0/3 executed epochs");
        });
    const auto failed = WaitForTaskTerminalState(failed_id);
    Check(failed && failed->GetState() == cyxwiz::TaskState::Failed,
          "explicit failure should retain the failed task state");
    Check(failed->GetErrorMessage() ==
              "failed after 0/3 executed epochs",
          "failed task should retain its lifecycle detail");

    manager.Shutdown();
}

void CheckProgressSeries(const std::vector<float>& values,
                         const std::string& context) {
    Check(!values.empty(), context + " should report progress");
    float previous = -1.0f;
    for (float value : values) {
        Check(std::isfinite(value) && value >= 0.0f && value <= 1.0f,
              context + " progress should remain in [0, 1]");
        Check(value >= previous,
              context + " progress should be monotonic");
        previous = value;
    }
    Check(std::abs(values.back() - 1.0f) < 1e-6f,
          context + " should finish at one");
}

double ReadFirstFloatValue(const std::shared_ptr<arrow::Table>& table,
                           const std::string& column_name) {
    const int column_index = table->schema()->GetFieldIndex(column_name);
    Check(column_index >= 0, "scaled output keeps requested column");

    auto column = table->column(column_index);
    Check(column && column->num_chunks() > 0, "scaled column has chunks");
    auto chunk = column->chunk(0);

    if (chunk->type_id() == arrow::Type::FLOAT) {
        auto values = std::static_pointer_cast<arrow::FloatArray>(chunk);
        return static_cast<double>(values->Value(0));
    }
    if (chunk->type_id() == arrow::Type::DOUBLE) {
        auto values = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        return values->Value(0);
    }

    Check(false, "scaled column is floating point");
    return 0.0;
}

double ReadNumericValue(const std::shared_ptr<arrow::Table>& table,
                        const std::string& column_name,
                        int64_t row_index) {
    const int column_index = table->schema()->GetFieldIndex(column_name);
    Check(column_index >= 0, "numeric output keeps requested column");

    auto column = table->column(column_index);
    Check(column && column->num_chunks() > 0, "numeric column has chunks");
    auto scalar_result = column->GetScalar(row_index);
    Check(scalar_result.ok(), "numeric scalar can be read");
    auto scalar = *scalar_result;
    Check(scalar && scalar->is_valid, "numeric scalar is not null");

    switch (scalar->type->id()) {
        case arrow::Type::INT8:
            return std::static_pointer_cast<arrow::Int8Scalar>(scalar)->value;
        case arrow::Type::INT16:
            return std::static_pointer_cast<arrow::Int16Scalar>(scalar)->value;
        case arrow::Type::INT32:
            return std::static_pointer_cast<arrow::Int32Scalar>(scalar)->value;
        case arrow::Type::INT64:
            return static_cast<double>(
                std::static_pointer_cast<arrow::Int64Scalar>(scalar)->value);
        case arrow::Type::UINT8:
            return std::static_pointer_cast<arrow::UInt8Scalar>(scalar)->value;
        case arrow::Type::UINT16:
            return std::static_pointer_cast<arrow::UInt16Scalar>(scalar)->value;
        case arrow::Type::UINT32:
            return std::static_pointer_cast<arrow::UInt32Scalar>(scalar)->value;
        case arrow::Type::UINT64:
            return static_cast<double>(
                std::static_pointer_cast<arrow::UInt64Scalar>(scalar)->value);
        case arrow::Type::FLOAT:
            return std::static_pointer_cast<arrow::FloatScalar>(scalar)->value;
        case arrow::Type::DOUBLE:
            return std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
        default:
            Check(false, "numeric scalar has supported type");
            return 0.0;
    }
}

std::string ReadStringValue(const std::shared_ptr<arrow::Table>& table,
                            const std::string& column_name,
                            int64_t row_index) {
    const int column_index = table->schema()->GetFieldIndex(column_name);
    Check(column_index >= 0, "string output keeps requested column");

    auto column = table->column(column_index);
    Check(column && column->num_chunks() > 0, "string column has chunks");
    int64_t remaining = row_index;
    for (const auto& chunk : column->chunks()) {
        if (remaining >= chunk->length()) {
            remaining -= chunk->length();
            continue;
        }
        Check(!chunk->IsNull(remaining), "string scalar is not null");
        if (chunk->type_id() == arrow::Type::STRING) {
            return std::static_pointer_cast<arrow::StringArray>(chunk)->GetString(remaining);
        }
        if (chunk->type_id() == arrow::Type::LARGE_STRING) {
            return std::static_pointer_cast<arrow::LargeStringArray>(chunk)->GetString(remaining);
        }
        break;
    }

    Check(false, "string value has supported type");
    return {};
}

std::string JsonEscapePath(std::string path) {
    std::string escaped;
    escaped.reserve(path.size());
    for (char c : path) {
        if (c == '\\') {
            escaped += "\\\\";
        } else {
            escaped += c;
        }
    }
    return escaped;
}

std::set<std::string> ValidationCapabilityNodeNames() {
    std::set<std::string> names;
    for (const auto& capability :
         cyxwiz::GetPipelineRequiredParameterRuntimeCapabilities()) {
        names.insert(capability.legacy_type_name);
    }
    for (const auto& capability :
         cyxwiz::GetPipelineAllowedParameterValuesRuntimeCapabilities()) {
        names.insert(capability.legacy_type_name);
    }
    for (const auto& capability :
         cyxwiz::GetPipelineIntegerParameterRuntimeCapabilities()) {
        names.insert(capability.legacy_type_name);
    }
    for (const auto& capability :
         cyxwiz::GetPipelineFloatParameterRuntimeCapabilities()) {
        names.insert(capability.legacy_type_name);
    }
    return names;
}

const std::set<std::string>& BadSchemaRoutingCoverageNodeNames() {
    static const std::set<std::string> names = {
        "ACFNode",
        "ARIMAForecaster",
        "Binning",
        "BinningNode",
        "CalculatorNode",
        "CellExtractor",
        "CellUpdater",
        "ClassificationMetricsNode",
        "CombinePredictions",  // test_combine_predictions: missing columns, unknown method
        "ConfusionMatrixNode",
        "Convolution1D",
        "CountVectorizer",
        "DataConvert",
        "DataInput",
        "DataOutput",
        "DBSCANCluster",
        "DecisionTreeClassifier",
        "Differencing",
        "ExponentialSmoothing",
        "FFTNode",
        "FileInput",
        "FillMissing",
        "FilterDesigner",
        "IFFTNode",
        "WaveletTransform",
        "FilterRows",
        "GMMCluster",
        "GradientBoostingClassifier",
        "GroupBy",
        "HierarchicalCluster",
        "Join",
        "JSONPathExtractor",
        "KMeansCluster",
        "KNNClassifier",
        "TSNENode",
        "TruncatedSVD",
        "Whitening",
        "LinearSolve",
        "PortfolioWeights",
        "UMAPNode",
        "LabelEncoder",
        "LinearRegressionNode",
        "LogisticRegressionNode",
        "LogTransform",
        "MathFormula",
        "NaiveBayesClassifier",
        "NERSequenceBuilder",
        "NERTagVocabulary",
        "OrdinalEncoder",
        "OutlierDetector",
        "PACFNode",
        "ParquetInput",
        "PCANode",
        "PolynomialFeatures",
        "PolynomialFeaturesNode",
        "PolynomialRegressionNode",
        "POSVocabulary",
        "PRCurveNode",
        "RegexTester",
        "RegressionMetricsNode",
        "RenameColumns",
        "RandomForestClassifier",
        "RobustScaler",
        "HypothesisTest",
        "MaxAbsScaler",
        "MinMaxScaler",
        "QuantileTransform",
        "PowerTransform",
        "ROCCurveNode",
        "RowToColumnNames",
        "RuleEngine",
        "SaveDataset",
        "SeasonalityDetector",
        "SelectColumns",
        "SentimentAnalyzer",
        "SortRows",
        "SQLQuery",
        "StationarityTest",
        "StandardScaler",
        "StringManipulation",
        "SVMClassifier",
        "SVMRegressor",
        "CoxModel",
        "TableCropper",
        "TargetEncoder",
        "TreeModelPredictor",
        "TextClean",
        "TextCleanNode",
        "TextTokenize",
        "TextTokenizer",
        "TextVectorize",
        "TFIDFVectorizer",
        "TimeSeriesDecomposition",
        "TimeSeriesFeatures",
        "TimeSeriesLag",
        "TimeSeriesSegment",
        "TimeSeriesSplit",
        "TimeSeriesWindow",
        "TokenVocabulary",
        "TSDiff",
        "TSFeatures",
        "TSLag",
        "TestEvaluationNode",
        "CrossValidationNode",
        "LearningCurvesNode",
        "TSWindow",
        "ValueCounts",
        "WordEmbeddings",
    };
    return names;
}

void CheckValidationBadSchemaRoutingCoverage() {
    const auto validation_nodes = ValidationCapabilityNodeNames();
    const auto& covered_nodes = BadSchemaRoutingCoverageNodeNames();

    for (const auto& validation_node : validation_nodes) {
        Check(covered_nodes.count(validation_node) > 0,
              "central validation capability lacks bad-schema routing coverage: " +
                  validation_node);
    }
    for (const auto& covered_node : covered_nodes) {
        Check(validation_nodes.count(covered_node) > 0,
              "bad-schema routing coverage entry no longer has a central "
              "validation capability: " + covered_node);
    }
}

void CheckTrack70RowAndColumnLimits() {
    namespace fs = std::filesystem;

    auto& registry = cyxwiz::DataRegistry::Instance();
    const fs::path csv_path =
        fs::temp_directory_path() / "cyxwiz_track70_ingestion_limits.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "feature,label\n"
            << "1,0\n"
            << "2,0\n"
            << "3,1\n"
            << "4,1\n"
            << "5,1\n";
    }

    registry.UnregisterTabularDataset("track70_limited_arrow");
    std::vector<float> arrow_progress;
    auto limited_arrow = registry.LoadCSVToArrow(
        csv_path.string(),
        "track70_limited_arrow",
        true,
        ',',
        0,
        2,
        cyxwiz::DefaultTabularMissingValueTokens(),
        {"label"},
        '.',
        false,
        [&](float progress, const std::string&) {
            arrow_progress.push_back(progress);
            return true;
        });
    Check(limited_arrow && limited_arrow->GetNumRows() == 2 &&
              limited_arrow->GetNumColumns() == 1 &&
              limited_arrow->GetColumnNames()[0] == "label",
          "in-memory CSV load should enforce row and named-column limits");
    CheckProgressSeries(arrow_progress, "in-memory CSV load");
    registry.UnregisterTabularDataset("track70_limited_arrow");
    limited_arrow.reset();

    // Re-Apply must be transactional: a cancelled replacement keeps the
    // previously registered dataset available under the same key.
    registry.UnregisterTabularDataset("track70_transactional_arrow");
    auto prior_arrow = registry.LoadCSVToArrow(
        csv_path.string(), "track70_transactional_arrow", true, ',', 0, 2,
        cyxwiz::DefaultTabularMissingValueTokens(), {}, '.', false);
    Check(prior_arrow && prior_arrow->GetNumRows() == 2,
          "transaction fixture should register its initial dataset");
    const auto cancelled_backend = registry.LoadTabularCSV(
        csv_path.string(), "track70_transactional_arrow", true, ',', 0, 5,
        false, cyxwiz::DefaultTabularMissingValueTokens(), {}, '.', false,
        [](float, const std::string&) { return false; });
    auto retained_arrow =
        registry.GetArrowDataset("track70_transactional_arrow");
    Check(cancelled_backend ==
              cyxwiz::DataRegistry::TabularLoadBackend::Failed &&
              retained_arrow == prior_arrow && retained_arrow->GetNumRows() == 2,
          "cancelled re-Apply should retain the previous registered dataset");
    registry.UnregisterTabularDataset("track70_transactional_arrow");
    retained_arrow.reset();
    prior_arrow.reset();

    registry.UnregisterTabularDataset("track70_limited_parquet");
    std::vector<float> parquet_progress;
    const auto limited_backend = registry.LoadTabularCSV(
        csv_path.string(),
        "track70_limited_parquet",
        true,
        ',',
        0,
        3,
        true,
        cyxwiz::DefaultTabularMissingValueTokens(),
        {"feature"},
        '.',
        false,
        [&](float progress, const std::string&) {
            parquet_progress.push_back(progress);
            return true;
        });
    Check(
        limited_backend ==
            cyxwiz::DataRegistry::TabularLoadBackend::DiskBacked,
        "forced disk-backed CSV row-limit fixture should use Parquet");
    CheckProgressSeries(parquet_progress, "disk-backed CSV load");
    auto limited_parquet =
        registry.GetParquetBackedDataset("track70_limited_parquet");
    Check(limited_parquet && limited_parquet->GetNumRows() == 3 &&
              limited_parquet->GetNumColumns() == 1 &&
              limited_parquet->GetColumnNames()[0] == "feature",
          "disk-backed CSV should enforce row and named-column limits");
    const std::string limited_cache_path =
        limited_parquet ? limited_parquet->GetFilePath() : std::string{};
    registry.UnregisterTabularDataset("track70_limited_parquet");
    limited_parquet.reset();

    const fs::path decimal_csv_path =
        fs::temp_directory_path() / "cyxwiz_track70_decimal_comma.csv";
    {
        std::ofstream csv(decimal_csv_path, std::ios::binary | std::ios::trunc);
        csv << "load;target\n"
            << "71,7703;1\n"
            << "-2,5;0\n";
    }

    registry.UnregisterTabularDataset("track70_decimal_arrow");
    auto decimal_arrow = registry.LoadCSVToArrow(
        decimal_csv_path.string(),
        "track70_decimal_arrow",
        true,
        ';',
        0,
        0,
        cyxwiz::DefaultTabularMissingValueTokens(),
        {},
        ',',
        false);
    Check(decimal_arrow &&
              decimal_arrow->GetSchema()->field(0)->type()->id() ==
                  arrow::Type::DOUBLE &&
              std::abs(ReadNumericValue(
                           decimal_arrow->GetArrowTable(), "load", 0) -
                       71.7703) < 1e-9,
          "semicolon CSV should infer comma-decimal values as numeric on the responsive path");
    registry.UnregisterTabularDataset("track70_decimal_arrow");
    decimal_arrow.reset();

    registry.UnregisterTabularDataset("track70_decimal_parquet");
    const auto decimal_backend = registry.LoadTabularCSV(
        decimal_csv_path.string(),
        "track70_decimal_parquet",
        true,
        ';',
        0,
        0,
        true,
        cyxwiz::DefaultTabularMissingValueTokens(),
        {},
        ',',
        false);
    Check(
        decimal_backend ==
            cyxwiz::DataRegistry::TabularLoadBackend::DiskBacked,
        "forced disk-backed comma-decimal fixture should use Parquet");
    auto decimal_parquet =
        registry.GetParquetBackedDataset("track70_decimal_parquet");
    auto decimal_table = decimal_parquet
        ? decimal_parquet->ReadRowGroup(0)
        : nullptr;
    Check(decimal_table &&
              decimal_table->schema()->field(0)->type()->id() ==
                  arrow::Type::DOUBLE &&
              std::abs(ReadNumericValue(decimal_table, "load", 1) + 2.5) <
                  1e-9,
          "disk-backed CSV should preserve comma-decimal numeric values");
    const std::string decimal_cache_path =
        decimal_parquet ? decimal_parquet->GetFilePath() : std::string{};
    registry.UnregisterTabularDataset("track70_decimal_parquet");
    decimal_parquet.reset();

    const fs::path preflight_path =
        fs::temp_directory_path() / "cyxwiz_track70_schema_preflight.csv";
    {
        std::ofstream csv(preflight_path, std::ios::binary | std::ios::trunc);
        csv << "load;target\n";
        for (int i = 0; i < 200; ++i) {
            csv << (i % 10 == 0 ? "71,5" : "71") << ";1\n";
        }
    }
    Check(cyxwiz::CsvSourceSamplesContainDecimalValues(
              preflight_path.string(), ',', 0, 128, 8),
          "bounded schema preflight should detect decimal values outside the header");

    const fs::path cache_source_path =
        fs::temp_directory_path() / "cyxwiz_track70_persistent_cache.csv";
    const auto write_cache_source = [&](int first_value) {
        std::ofstream csv(
            cache_source_path, std::ios::binary | std::ios::trunc);
        csv << "feature,label\n"
            << first_value << ",0\n"
            << "2,1\n";
    };
    write_cache_source(1);

    registry.UnregisterTabularDataset("track70_persistent_cache");
    std::string initial_cache_status;
    const auto initial_cache_backend = registry.LoadTabularCSV(
        cache_source_path.string(), "track70_persistent_cache", true, ',',
        0, 0, false, cyxwiz::DefaultTabularMissingValueTokens(), {}, '.',
        false, {}, &initial_cache_status);
    Check(initial_cache_backend ==
              cyxwiz::DataRegistry::TabularLoadBackend::InMemory &&
              initial_cache_status.find("persistent cache ready") !=
                  std::string::npos,
          "first in-memory ingestion should create a persistent cache");
    registry.UnregisterTabularDataset("track70_persistent_cache");

    std::string restored_cache_status;
    const auto restored_cache_backend = registry.LoadTabularCSV(
        cache_source_path.string(), "track70_persistent_cache", true, ',',
        0, 0, false, cyxwiz::DefaultTabularMissingValueTokens(), {}, '.',
        false, {}, &restored_cache_status);
    Check(restored_cache_backend ==
              cyxwiz::DataRegistry::TabularLoadBackend::InMemory &&
              restored_cache_status ==
                  "Restored from persistent ingestion cache",
          "second in-memory ingestion should restore the persistent cache");
    registry.UnregisterTabularDataset("track70_persistent_cache");

    write_cache_source(9);
    fs::last_write_time(
        cache_source_path,
        fs::file_time_type::clock::now() + std::chrono::seconds(2));
    std::string invalidated_cache_status;
    const auto invalidated_cache_backend = registry.LoadTabularCSV(
        cache_source_path.string(), "track70_persistent_cache", true, ',',
        0, 0, false, cyxwiz::DefaultTabularMissingValueTokens(), {}, '.',
        false, {}, &invalidated_cache_status);
    auto invalidated_dataset =
        registry.GetArrowDataset("track70_persistent_cache");
    Check(invalidated_cache_backend ==
              cyxwiz::DataRegistry::TabularLoadBackend::InMemory &&
              invalidated_cache_status !=
                  "Restored from persistent ingestion cache" &&
              invalidated_dataset &&
              std::abs(ReadNumericValue(
                           invalidated_dataset->GetArrowTable(),
                           "feature", 0) - 9.0) < 1e-9,
          "source modification should invalidate and rebuild the ingestion cache");
    registry.UnregisterTabularDataset("track70_persistent_cache");
    invalidated_dataset.reset();

    std::error_code remove_error;
    fs::remove(csv_path, remove_error);
    fs::remove(decimal_csv_path, remove_error);
    fs::remove(preflight_path, remove_error);
    fs::remove(cache_source_path, remove_error);
    if (!limited_cache_path.empty()) {
        fs::remove(limited_cache_path, remove_error);
    }
    if (!decimal_cache_path.empty()) {
        fs::remove(decimal_cache_path, remove_error);
    }
    const fs::path cache_root = cyxwiz::ParquetBackedDataset::GetCacheDir();
    if (fs::exists(cache_root)) {
        for (const auto& entry : fs::directory_iterator(cache_root)) {
            if (!entry.is_regular_file()) continue;
            const std::string filename = entry.path().filename().string();
            if (filename.rfind("cyxwiz_track70_persistent_cache_", 0) == 0 ||
                filename.rfind("cyxwiz_track70_schema_preflight_", 0) == 0) {
                fs::remove(entry.path(), remove_error);
            }
        }
    }
}

// TOFIX134 P2: the Plot node's result lane runs only the nodes above the
// plot (a graph with a Dense layer beside them still runs) and finds the
// table of the node wired into the plot.
void CheckPlotLaneRunsOnlyTheClosure() {
    namespace fs = std::filesystem;
    using gui::MLNode;
    using gui::NodeLink;
    using gui::NodeType;
    const fs::path csv_path = fs::temp_directory_path() / "cyxwiz_plot_lane.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "x,y,class\n1,10,a\n2,20,b\n3,30,a\n4,40,b\n";
    }
    int pin = 5000;
    const auto node = [&pin](int id, NodeType type, const char* name, int ins, int outs) {
        MLNode n{};
        n.id = id;
        n.type = type;
        n.name = name;
        for (int i = 0; i < ins; ++i) { gui::NodePin p{}; p.id = pin++; p.is_input = true; n.inputs.push_back(p); }
        for (int i = 0; i < outs; ++i) { gui::NodePin p{}; p.id = pin++; n.outputs.push_back(p); }
        return n;
    };
    MLNode input = node(93001, NodeType::DataInput, "Data Input", 0, 1);
    input.parameters = {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                        {"has_header", "true"}, {"delimiter", ","}, {"decimal_point", "."},
                        {"skip_rows", "0"}, {"max_rows", "0"}, {"missing_value_tokens", ""},
                        {"selected_columns", "[]"}, {"force_disk_backed", "false"}};
    MLNode filter = node(93002, NodeType::FilterRows, "Filter Rows", 1, 1);
    filter.parameters["condition"] = "x > 1";
    MLNode dense = node(93003, NodeType::Dense, "Dense", 1, 1);
    MLNode plot = node(93009, NodeType::DescribeStats, "Plot", 1, 0);
    const auto link = [](int id, const MLNode& a, const MLNode& b) {
        NodeLink l{};
        l.id = id;
        l.from_node = a.id;
        l.from_pin = a.outputs[0].id;
        l.to_node = b.id;
        l.to_pin = b.inputs[0].id;
        return l;
    };
    const std::vector<MLNode> nodes = {input, filter, dense, plot};
    const std::vector<NodeLink> links = {link(1, input, filter), link(2, filter, dense), link(3, filter, plot)};
    const auto plan = cyxwiz::plot::PlanNodeResult(93009, nodes, links, [](const std::string&) { return false; });
    Check(plan.state == cyxwiz::plot::NodeResultPlan::State::Run, "plot lane: the closure is runnable");
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(plan.pipeline_json),
          "plot lane: the closure runs although Dense sits beside it: " + executor.GetLastError());
    const auto it = executor.NodeResults().find(plan.feeder_id);
    Check(it != executor.NodeResults().end(), "plot lane: the feeder's result is named");
    auto table = cyxwiz::DataRegistry::Instance().GetArrowDataset(it->second);
    Check(table && table->GetNumRows() == 3, "plot lane: the filtered table (3 of 4 rows) is in the registry");
    std::error_code error;
    fs::remove(csv_path, error);
    std::cout << "plot lane: closure only, feeder result found (" << it->second << ")\n";
}

void CheckDataInputQuoteCharacter() {
    // TOFIX129 B-3: Data Input's quote character reaches every CSV reader,
    // and a UTF-8 byte order mark is not part of the first column's name.
    namespace fs = std::filesystem;
    auto& registry = cyxwiz::DataRegistry::Instance();
    const fs::path csv_path = fs::temp_directory_path() / "cyxwiz_quote_char.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "text,label\n'a, b',x\n'c',y\n";
    }
    const auto first_text = [](const std::shared_ptr<arrow::Table>& table) {
        const auto column = table ? table->GetColumnByName("text") : nullptr;
        const auto value = column ? column->GetScalar(0) : arrow::Result<std::shared_ptr<arrow::Scalar>>();
        return value.ok() ? (*value)->ToString() : std::string("<none>");
    };

    auto in_memory = registry.LoadCSVToArrow(
        csv_path.string(), "quote_char_memory", true, ',', 0, 0,
        cyxwiz::DefaultTabularMissingValueTokens(), {}, '.', false, {}, '\'');
    Check(in_memory && in_memory->GetNumRows() == 2 && in_memory->GetNumColumns() == 2 &&
              first_text(in_memory->GetArrowTable()) == "a, b",
          "quote character ' reads 'a, b' as one value in memory: " +
              (in_memory ? first_text(in_memory->GetArrowTable()) : std::string("not loaded")));
    registry.UnregisterTabularDataset(in_memory->GetName());

    registry.UnregisterTabularDataset("quote_char_disk");
    const auto disk = registry.LoadTabularCSV(
        csv_path.string(), "quote_char_disk", true, ',', 0, 0, true,
        cyxwiz::DefaultTabularMissingValueTokens(), {}, '.', false, {}, nullptr, {}, '\'');
    auto parquet = registry.GetParquetBackedDataset("quote_char_disk");
    Check(disk == cyxwiz::DataRegistry::TabularLoadBackend::DiskBacked && parquet &&
              first_text(parquet->ReadRowGroup(0)) == "a, b",
          "quote character ' reaches the Parquet conversion");
    const std::string disk_cache = parquet ? parquet->GetFilePath() : std::string{};
    registry.UnregisterTabularDataset("quote_char_disk");
    parquet.reset();

    nlohmann::json pipeline;
    pipeline["nodes"] = nlohmann::json::array({{
        {"id", 7101}, {"type", "DataInput"}, {"name", "Quoted"},
        {"parameters", {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                        {"has_header", "true"}, {"delimiter", ","}, {"decimal_point", "."},
                        {"quote_char", "'"}, {"skip_rows", "0"}, {"max_rows", "0"},
                        {"missing_value_tokens", ""}, {"selected_columns", "[]"},
                        {"force_disk_backed", "false"}}}}});
    pipeline["links"] = nlohmann::json::array();
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(pipeline.dump()),
          "a DataInput with quote_char runs: " + executor.GetLastError());
    const auto result = executor.NodeResults().find(7101);
    const auto loaded = result == executor.NodeResults().end()
        ? nullptr : registry.GetArrowDataset(result->second);
    Check(loaded && loaded->GetNumColumns() == 2 && first_text(loaded->GetArrowTable()) == "a, b",
          "the pipeline executor applies the node's quote_char");

    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "\xEF\xBB\xBFtext,label\nhello,x\n";
    }
    auto bom = registry.LoadCSVToArrow(csv_path.string(), "quote_char_bom");
    Check(bom && bom->GetSchema()->field(0)->name() == "text",
          "a UTF-8 byte order mark is skipped by the CSV load");
    registry.UnregisterTabularDataset(bom->GetName());

    std::error_code error;
    fs::remove(csv_path, error);
    if (!disk_cache.empty()) fs::remove(disk_cache, error);
    std::cout << "data input: quote character in memory, on disk and in the executor; BOM skipped\n";
}

void CheckPipelineDataInputUsesProjectIngestionCache() {
    namespace fs = std::filesystem;

    auto& registry = cyxwiz::DataRegistry::Instance();
    const fs::path csv_path =
        fs::temp_directory_path() /
        "cyxwiz_pipeline_executor_ingestion_cache.csv";
    const fs::path cache_root =
        fs::temp_directory_path() /
        "cyxwiz_pipeline_executor_project_cache";
    std::error_code error;
    fs::remove(csv_path, error);
    fs::remove_all(cache_root, error);
    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "timestamp,value\n"
            << "2020-01-01 00:00:00,1\n"
            << "2020-01-01 00:00:10,2\n";
    }

    const std::string pipeline_json =
        R"({"nodes":[)"
        R"({"id":91001,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true","delimiter":",",)"
        R"("decimal_point":".","skip_rows":"0","max_rows":"0",)"
        R"("missing_value_tokens":"","selected_columns":"[]",)"
        R"("force_disk_backed":"false"}})"
        R"(],"links":[]})";

    registry.UnregisterTabularDataset("ds_datainput_91001");
    cyxwiz::PipelineExecutor first;
    first.SetIngestionCacheRoot(cache_root.string());
    Check(first.ExecutePipeline(pipeline_json),
          "Pipeline DataInput first cached load should execute: " +
              first.GetLastError());
    auto first_dataset =
        registry.GetArrowDataset("ds_datainput_91001");
    Check(first_dataset && first_dataset->GetNumRows() == 2,
          "Pipeline DataInput should register the in-memory Arrow dataset");

    std::vector<fs::path> cache_files;
    if (fs::exists(cache_root)) {
        for (const auto& entry : fs::directory_iterator(cache_root)) {
            if (entry.is_regular_file() &&
                entry.path().extension() == ".parquet") {
                cache_files.push_back(entry.path());
            }
        }
    }
    Check(cache_files.size() == 1,
          "Pipeline DataInput should write one persistent Parquet artifact "
          "under the configured project ingestion-cache root");

    registry.UnregisterTabularDataset("ds_datainput_91001");
    cyxwiz::PipelineExecutor second;
    second.SetIngestionCacheRoot(cache_root.string());
    Check(second.ExecutePipeline(pipeline_json),
          "Pipeline DataInput cached reload should execute: " +
              second.GetLastError());
    auto restored_dataset =
        registry.GetArrowDataset("ds_datainput_91001");
    Check(restored_dataset && restored_dataset->GetNumRows() == 2,
          "Pipeline DataInput should restore the cached Arrow dataset");

    // The same file loaded again under another name (Apply after a run, or a
    // run after Apply) shares the table instead of a second copy (TOFIX157);
    // a changed file is read again.
    {
        std::string status;
        Check(registry.LoadTabularCSV(csv_path.string(), "applied_91001", true, ',', 0, 0, false,
                                      cyxwiz::ParseMissingValueTokens(""), {}, '.', true, {}, &status,
                                      cache_root.string()) == cyxwiz::DataRegistry::TabularLoadBackend::InMemory,
              "the second load of the same CSV runs");
        auto applied = registry.GetArrowDataset("applied_91001");
        Check(applied && applied->GetArrowTable() == restored_dataset->GetArrowTable() &&
                  status.find("Shared with ds_datainput_91001") != std::string::npos,
              "the same CSV with the same options shares the loaded table (" + status + ")");
        Check(registry.LoadTabularCSV(csv_path.string(), "applied_rows_91001", true, ',', 0, 1, false,
                                      cyxwiz::ParseMissingValueTokens(""), {}, '.', true, {}, &status,
                                      cache_root.string()) == cyxwiz::DataRegistry::TabularLoadBackend::InMemory &&
                  registry.GetArrowDataset("applied_rows_91001")->GetNumRows() == 1,
              "another option (max_rows 1) reads its own table");
        {
            std::ofstream csv(csv_path, std::ios::binary | std::ios::app);
            csv << "2020-01-01 00:00:20,3\n";
        }
        Check(registry.LoadTabularCSV(csv_path.string(), "applied_changed_91001", true, ',', 0, 0, false,
                                      cyxwiz::ParseMissingValueTokens(""), {}, '.', true, {}, &status,
                                      cache_root.string()) == cyxwiz::DataRegistry::TabularLoadBackend::InMemory &&
                  registry.GetArrowDataset("applied_changed_91001")->GetNumRows() == 3,
              "a changed file is read again (" + status + ")");
        registry.UnregisterTabularDataset("applied_91001");
        registry.UnregisterTabularDataset("applied_rows_91001");
        registry.UnregisterTabularDataset("applied_changed_91001");
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);  // the two rows the cases below read
        csv << "timestamp,value\n"
            << "2020-01-01 00:00:00,1\n"
            << "2020-01-01 00:00:10,2\n";
    }

    registry.UnregisterTabularDataset("ds_datainput_91001");
    const std::string disk_backed_json =
        R"({"nodes":[)"
        R"({"id":91002,"type":"DataInput","name":"DiskInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true","delimiter":",",)"
        R"("force_disk_backed":"true"}},)"
        R"({"id":91003,"type":"SortRows","name":"Rows","parameters":{"columns":"value","order":"DESC"}})"
        R"(],"links":[{"start_node":91002,"end_node":91003}]})";
    // TOFIX154: a disk-backed Data Input feeds the next step, which reads it
    // whole when that fits the data budget, and stops before loading if not.
    cyxwiz::PipelineExecutor disk_backed;
    disk_backed.SetIngestionCacheRoot(cache_root.string());
    Check(disk_backed.ExecutePipeline(disk_backed_json),
          "a disk-backed Data Input should feed the next step: " + disk_backed.GetLastError());
    Check(registry.IsParquetBackedDataset("ds_datainput_91002"),
          "the disk-backed Data Input stays a Parquet file");
    const auto disk_facts = disk_backed.GetNodeRunFacts();
    Check(disk_facts.count(91002) && disk_facts.at(91002).rows == 2,
          "the disk-backed Data Input reports its rows");
    Check(disk_facts.count(91003) && disk_facts.at(91003).rows == 2,
          "the step after it reads every row");
    // Under a tiny budget: a SQL step (SortRows) still runs, DuckDB reading
    // the file and writing its result to disk; a step that needs its input
    // whole (RobustScaler: quantiles) stops before loading.
    cyxwiz::SetDataBudgetBytes(1);
    cyxwiz::PipelineExecutor over_budget;
    over_budget.SetIngestionCacheRoot(cache_root.string());
    Check(over_budget.ExecutePipeline(disk_backed_json),
          "a SQL step runs over a file under any budget: " + over_budget.GetLastError());
    Check(registry.IsParquetBackedDataset("ds_sort_91003") &&
              over_budget.GetNodeRunFacts().at(91003).rows == 2,
          "its result over the threshold stays on disk");
    std::string scaler_json = disk_backed_json;
    const std::string sort_step = R"({"id":91003,"type":"SortRows","name":"Rows","parameters":{"columns":"value","order":"DESC"}})";
    scaler_json.replace(scaler_json.find(sort_step), sort_step.size(),
        R"({"id":91003,"type":"RobustScaler","name":"Scale","parameters":{"columns":"value"}})");
    cyxwiz::PipelineExecutor whole_table;
    whole_table.SetIngestionCacheRoot(cache_root.string());
    Check(!whole_table.ExecutePipeline(scaler_json) &&
              whole_table.GetLastError().find("over the data budget") != std::string::npos,
          "a step that reads its input whole stops before loading over the budget: " +
              whole_table.GetLastError());
    cyxwiz::SetDataBudgetBytes(0);
    registry.UnregisterTabularDataset("ds_sort_91003");

    registry.UnregisterTabularDataset("ds_datainput_91002");
    registry.UnregisterTabularDataset("ds_datainput_91002_in_memory");
    fs::remove(csv_path, error);
    fs::remove_all(cache_root, error);
}

void CheckFocusedExportOutputPaths() {
    namespace fs = std::filesystem;

    auto& registry = cyxwiz::DataRegistry::Instance();
    const fs::path csv_path =
        fs::temp_directory_path() / "cyxwiz_focused_export_paths.csv";
    const fs::path parquet_dir =
        fs::temp_directory_path() / "cyxwiz_focused_export_parquet_dir";
    const fs::path default_root =
        fs::temp_directory_path() / "cyxwiz_focused_export_defaults";
    const fs::path data_output_default = default_root / "ds_datainput_90001.csv";
    const fs::path csv_default = default_root / "ds_datainput_90003.csv";
    const fs::path json_default = default_root / "ds_datainput_90005.json";
    const fs::path parquet_dir_file = parquet_dir / "ds_datainput_90007.parquet";

    fs::remove(csv_path);
    fs::remove_all(default_root);
    fs::remove_all(parquet_dir);

    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "x,y\n1,10\n2,20\n";
    }

    const std::string data_output_json =
        R"({"nodes":[)"
        R"({"id":90001,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":90002,"type":"DataOutput","name":"Output","parameters":{)"
        R"("format":"csv"}})"
        R"(],"links":[{"start_node":90001,"end_node":90002}]})";
    cyxwiz::PipelineExecutor data_output_executor;
    data_output_executor.SetExportRoot(default_root.string());
    Check(data_output_executor.ExecutePipeline(data_output_json),
          "DataOutput should default a missing file_path: " +
              data_output_executor.GetLastError());
    Check(fs::exists(data_output_default),
          "DataOutput should create a working-directory default CSV");

    const std::string export_csv_json =
        R"({"nodes":[)"
        R"({"id":90003,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":90004,"type":"ExportCSV","name":"Export","parameters":{}})"
        R"(],"links":[{"start_node":90003,"end_node":90004}]})";
    cyxwiz::PipelineExecutor export_csv_executor;
    export_csv_executor.SetExportRoot(default_root.string());
    Check(export_csv_executor.ExecutePipeline(export_csv_json),
          "ExportCSV should default a missing file_path: " +
              export_csv_executor.GetLastError());
    Check(fs::exists(csv_default),
          "ExportCSV should create a working-directory default CSV");

    const std::string export_json_json =
        R"({"nodes":[)"
        R"({"id":90005,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":90006,"type":"ExportJSON","name":"Export","parameters":{}})"
        R"(],"links":[{"start_node":90005,"end_node":90006}]})";
    cyxwiz::PipelineExecutor export_json_executor;
    export_json_executor.SetExportRoot(default_root.string());
    Check(export_json_executor.ExecutePipeline(export_json_json),
          "ExportJSON should default a missing file_path: " +
              export_json_executor.GetLastError());
    Check(fs::exists(json_default),
          "ExportJSON should create a working-directory default JSON");

    fs::create_directories(parquet_dir);
    const std::string export_parquet_json =
        R"({"nodes":[)"
        R"({"id":90007,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":90008,"type":"ExportParquet","name":"Export","parameters":{)"
        R"("path":")" + JsonEscapePath(parquet_dir.string()) + R"("}})"
        R"(],"links":[{"start_node":90007,"end_node":90008}]})";
    cyxwiz::PipelineExecutor export_parquet_executor;
    Check(export_parquet_executor.ExecutePipeline(export_parquet_json),
          "ExportParquet should append a filename for directory paths: " +
              export_parquet_executor.GetLastError());
    Check(fs::exists(parquet_dir_file),
          "ExportParquet should create a Parquet file inside the selected directory");

    // Lineage (TOFIX148 Publish): an export writes <file>.lineage.json naming
    // the graph, its steps in run order, the input's digest, the checks and the result.
    {
        const fs::path lineage_out = parquet_dir / "with_lineage.parquet";
        const std::string lineage_json =
            R"({"graph":"D:/demo/graph.cyxgraph","nodes":[)"
            R"({"id":90009,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":90010,"type":"RowCountCheck","name":"Check: two rows","recipe":"r1","parameters":{)"
            R"("check":"row_count","expected_rows":"2"}},)"
            R"({"id":90011,"type":"ExportParquet","name":"Export","parameters":{)"
            R"("path":")" + JsonEscapePath(lineage_out.string()) + R"("}})"
            R"(],"links":[{"start_node":90009,"end_node":90010},{"start_node":90010,"end_node":90011}]})";
        cyxwiz::PipelineExecutor lineage_executor;
        Check(lineage_executor.ExecutePipeline(lineage_json), "export with a check should run: " + lineage_executor.GetLastError());
        cyxwiz::DatasetLineage lineage;
        std::string lineage_error;
        Check(cyxwiz::ReadLineage(lineage_out.string(), lineage, lineage_error), "lineage beside the export: " + lineage_error);
        Check(lineage.graph == "D:/demo/graph.cyxgraph", "lineage names the graph");
        Check(lineage.steps.size() == 2 && lineage.steps[0].type == "DataInput" && lineage.steps[1].type == "RowCountCheck",
              "lineage lists the steps above the export in run order");
        Check(lineage.recipe == "r1" && lineage.recipe_revision.size() == 12, "lineage names the recipe and its revision");
        Check(lineage.checks.size() == 1 && lineage.checks[0].passed, "lineage records the passed check");
        std::string csv_digest;
        Check(cyxwiz::Sha256File(csv_path, csv_digest, lineage_error) && lineage.inputs.size() == 1 &&
                  lineage.inputs[0].sha256 == csv_digest,
              "lineage records the input file's SHA-256");
        std::string out_digest;
        Check(cyxwiz::Sha256File(lineage_out, out_digest, lineage_error) && lineage.output.sha256 == out_digest,
              "lineage records the written file's SHA-256");
        Check(lineage.rows == 2 && lineage.columns == 2 && lineage.schema.size() == 2, "lineage records the result's shape");
        const auto& facts = lineage_executor.GetNodeRunFacts();
        Check(facts.count(90011) && facts.at(90011).written_path == lineage_out.string(), "run facts record the written path");
        registry.UnloadDataset("ds_datainput_90009");

        // Over the data budget's result threshold (TOFIX157): a CSV converted
        // to Parquet is hashed while it is converted (no second read); a
        // Parquet file opened in place is not read just to hash it: size and
        // write time identify it.
        const fs::path big_csv = parquet_dir / "lineage_big.csv";
        {
            std::ofstream out(big_csv, std::ios::binary | std::ios::trunc);
            out << "id,value\n";
            for (int i = 0; i < 200; ++i) out << i << "," << i * 3 << "\n";
        }
        const fs::path big_parquet = parquet_dir / "lineage_big.parquet";
        auto lineage_graph = [&](const fs::path& source, const std::string& type, const fs::path& out) {
            return std::string(R"({"nodes":[{"id":90021,"type":"DataInput","name":"Input","parameters":{"source_type":"file","file_path":")") +
                   JsonEscapePath(source.string()) + R"(","type":")" + type +
                   R"(","has_header":"true","force_disk_backed":"true"}},{"id":90022,"type":"ExportParquet","name":"Export","parameters":{"path":")" +
                   JsonEscapePath(out.string()) + R"("}}],"links":[{"start_node":90021,"end_node":90022}]})";
        };
        const fs::path big_out = parquet_dir / "lineage_big_out.parquet";
        const fs::path cache_root = fs::temp_directory_path() / "cyxwiz_lineage_digest_cache";
        std::error_code cleanup_error;
        fs::remove_all(cache_root, cleanup_error);
        cyxwiz::SetDataBudgetBytes(2048);
        {
            cyxwiz::PipelineExecutor converting;
            converting.SetIngestionCacheRoot(cache_root.string());
            Check(converting.ExecutePipeline(lineage_graph(big_csv, "csv", big_out)),
                  "a large CSV exports: " + converting.GetLastError());
            cyxwiz::DatasetLineage converted;
            Check(cyxwiz::ReadLineage(big_out.string(), converted, lineage_error), "lineage of the large CSV: " + lineage_error);
            std::string big_digest;
            Check(cyxwiz::Sha256File(big_csv, big_digest, lineage_error) && converted.inputs.size() == 1 &&
                      converted.inputs[0].sha256 == big_digest && converted.inputs[0].note.empty() &&
                      !converted.inputs[0].modified.empty(),
                  "the large CSV's SHA-256 comes from its conversion");
            Check(cyxwiz::KnownFileDigest(cyxwiz::FileStamp(big_csv), cache_root) == big_digest,
                  "the digest is kept beside the ingestion cache");
            registry.UnregisterTabularDataset("ds_datainput_90021");
        }
        {
            // A Parquet file of the same rows, opened in place.
            cyxwiz::PipelineExecutor writer;
            Check(writer.ExecutePipeline(lineage_graph(big_csv, "csv", big_parquet)), "write the large Parquet: " + writer.GetLastError());
            registry.UnregisterTabularDataset("ds_datainput_90021");
            cyxwiz::PipelineExecutor in_place;
            in_place.SetIngestionCacheRoot(cache_root.string());
            Check(in_place.ExecutePipeline(lineage_graph(big_parquet, "parquet", big_out)),
                  "a large Parquet exports: " + in_place.GetLastError());
            cyxwiz::DatasetLineage opened;
            Check(cyxwiz::ReadLineage(big_out.string(), opened, lineage_error), "lineage of the large Parquet: " + lineage_error);
            Check(opened.inputs.size() == 1 && opened.inputs[0].sha256.empty() &&
                      opened.inputs[0].note.find("not hashed") != std::string::npos && opened.inputs[0].bytes > 0 &&
                      !opened.inputs[0].modified.empty(),
                  "a large Parquet opened in place is identified by size and time, not read again");
            Check(cyxwiz::SummarizeLineage(opened).inputs.find("not hashed") != std::string::npos,
                  "the lineage summary says the input was not hashed");
            registry.UnregisterTabularDataset("ds_datainput_90021");
        }
        cyxwiz::SetDataBudgetBytes(0);

        // Exports write a table on disk a row group at a time (TOFIX157):
        // with a 1-byte budget nothing can be read whole, yet CSV, JSON and
        // Parquet exports of the 200 rows run, and the output's SHA-256 in
        // the lineage (hashed while writing) is the file's.
        cyxwiz::SetDataBudgetBytes(1);
        for (const std::string format : {"csv", "json", "parquet"}) {
            const fs::path out = parquet_dir / ("streamed." + format);
            const std::string type = format == "csv" ? "ExportCSV" : format == "json" ? "ExportJSON" : "ExportParquet";
            const std::string graph =
                std::string(R"({"nodes":[{"id":90031,"type":"DataInput","name":"Input","parameters":{"source_type":"file","file_path":")") +
                JsonEscapePath(big_parquet.string()) +
                R"(","type":"parquet","force_disk_backed":"true"}},{"id":90032,"type":")" + type +
                R"(","name":"Export","parameters":{"path":")" + JsonEscapePath(out.string()) +
                R"("}}],"links":[{"start_node":90031,"end_node":90032}]})";
            cyxwiz::PipelineExecutor streaming;
            Check(streaming.ExecutePipeline(graph), format + " export of a table on disk under a 1-byte budget: " + streaming.GetLastError());
            Check(registry.IsParquetBackedDataset("ds_datainput_90031") && !registry.GetArrowDataset("ds_datainput_90031_in_memory"),
                  format + ": the input stayed on disk (not read whole)");
            cyxwiz::DatasetLineage streamed;
            Check(cyxwiz::ReadLineage(out.string(), streamed, lineage_error), format + " lineage: " + lineage_error);
            std::string digest;
            Check(cyxwiz::Sha256File(out, digest, lineage_error) && streamed.output.sha256 == digest &&
                      streamed.output.bytes == fs::file_size(out) && streamed.rows == 200 && streamed.columns == 2,
                  format + ": rows, size and the SHA-256 hashed while writing match the file");
            registry.UnregisterTabularDataset("ds_datainput_90031");
        }
        {
            std::ifstream json(parquet_dir / "streamed.json");
            const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
            Check(text.rfind("[\n  {\"id\": 0, \"value\": 0},\n  {\"id\": 1, \"value\": 3},", 0) == 0 &&
                      text.size() > 4 && text.compare(text.size() - 4, 4, "}\n]\n") == 0,
                  "the JSON export is an array of objects, as before: " + text.substr(0, 60));
        }
        cyxwiz::SetDataBudgetBytes(0);
    }

    registry.UnloadDataset("ds_datainput_90001");
    registry.UnloadDataset("ds_datainput_90003");
    registry.UnloadDataset("ds_datainput_90005");
    registry.UnloadDataset("ds_datainput_90007");
    fs::remove(csv_path);
    fs::remove_all(default_root);
    fs::remove_all(parquet_dir);
}

void CheckFocusedExportParquetPathOnly() {
    namespace fs = std::filesystem;

    auto& registry = cyxwiz::DataRegistry::Instance();
    const fs::path csv_path =
        fs::temp_directory_path() / "cyxwiz_focused_export_parquet_only.csv";
    const fs::path parquet_dir =
        fs::temp_directory_path() / "cyxwiz_focused_export_parquet_only_dir";
    const fs::path parquet_dir_file = parquet_dir / "ds_datainput_90101.parquet";

    fs::remove(csv_path);
    fs::remove_all(parquet_dir);
    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "x,y\n1,10\n2,20\n";
    }
    fs::create_directories(parquet_dir);

    const std::string export_parquet_json =
        R"({"nodes":[)"
        R"({"id":90101,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":90102,"type":"ExportParquet","name":"Export","parameters":{)"
        R"("path":")" + JsonEscapePath(parquet_dir.string()) + R"("}})"
        R"(],"links":[{"start_node":90101,"end_node":90102}]})";
    cyxwiz::PipelineExecutor export_parquet_executor;
    Check(export_parquet_executor.ExecutePipeline(export_parquet_json),
          "ExportParquet should append a filename for directory paths: " +
              export_parquet_executor.GetLastError());
    Check(fs::exists(parquet_dir_file),
          "ExportParquet should create a Parquet file inside the selected directory");

    registry.UnloadDataset("ds_datainput_90101");
    fs::remove(csv_path);
    fs::remove_all(parquet_dir);
}
} // namespace

void CheckDocumentWindowPipeline() {
    namespace fs=std::filesystem;
    const auto dir=fs::temp_directory_path()/"cyxwiz_document_window_pipeline";
    fs::create_directories(dir);
    const auto csv=dir/"documents.csv", output=dir/"windows.parquet";
    { std::ofstream file(csv); file << "document_id,split,text,reference\nA,train,abcdefg,source:1\nB,train,XY,source:2\n"; }
    const std::string pipeline=
        R"({"nodes":[{"id":91001,"type":"DataInput","name":"Documents","parameters":{"source_type":"file","type":"csv","has_header":"true","file_path":")"+JsonEscapePath(csv.string())+
        R"("}},{"id":91002,"type":"TextTokenizer","name":"Document windows","parameters":{"text_col":"text","document_id_col":"document_id","split_col":"split","output_mode":"causal_windows","tokenizer_type":"3","lowercase":"false","max_length":"3","max_vocab_size":"260","min_word_freq":"1"}},{"id":91003,"type":"ExportParquet","name":"Export","parameters":{"file_path":")"+JsonEscapePath(output.string())+
        R"("}}],"links":[{"start_node":91001,"end_node":91002},{"start_node":91002,"end_node":91003}]})";
    { std::ofstream saved(dir/"pipeline.json"); saved<<pipeline; }
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(pipeline),"Document window pipeline: "+executor.GetLastError());
    auto produced=cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_operator_TextTokenizer_91002");
    Check(produced && produced->GetArrowTable()->num_rows()==4,"Document pipeline emits all four windows");
    const std::string reload=
        R"({"nodes":[{"id":91004,"type":"DataInput","name":"Reload","parameters":{"source_type":"file","type":"parquet","file_path":")"+JsonEscapePath(output.string())+R"("}}],"links":[]})";
    cyxwiz::PipelineExecutor loader;
    Check(loader.ExecutePipeline(reload),"Document window pipeline reload: "+loader.GetLastError());
    auto loaded=cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_datainput_91004");
    Check(loaded && produced->GetArrowTable()->Equals(*loaded->GetArrowTable(),true),"Pipeline export/reload preserves IDs, references and schema metadata");
    std::cout<<"Document window pipeline export/reload passed\n";
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
}

void CheckSqlPartQueries() {
    // TOFIX146 Workbench: "Run to part" and "rows after each part" run in
    // DuckDB exactly as the step does (read-only SqlTransform).
    arrow::Int64Builder ids;
    arrow::StringBuilder words;
    for (int64_t i = 1; i <= 4; ++i) {
        Check(ids.Append(i).ok() && words.Append("w" + std::to_string(i)).ok(), "build input");
    }
    std::shared_ptr<arrow::Array> id_array, word_array;
    Check(ids.Finish(&id_array).ok() && words.Finish(&word_array).ok(), "finish input");
    auto input = arrow::Table::Make(
        arrow::schema({arrow::field("id", arrow::int64()), arrow::field("word", arrow::utf8())}),
        {id_array, word_array});
    const std::string sql =
        "-- Two parts\n"
        "WITH a AS (SELECT * FROM input WHERE id > 1),\n"
        "-- keep two\n"
        "b AS (SELECT * FROM a WHERE id < 4)\n"
        "SELECT id, word FROM b ORDER BY id DESC;\n";
    const auto outline = cyxwiz::sqlstep::OutlineSqlQuery(sql);
    Check(outline.structured && outline.parts.size() == 3, "three parts");
    // A stop before the worker starts must skip setup, binding and execution.
    for (const auto mode : {cyxwiz::SqlRunMode::Check, cyxwiz::SqlRunMode::Run,
                            cyxwiz::SqlRunMode::Explain, cyxwiz::SqlRunMode::Profile}) {
        cyxwiz::SqlTransform stopped;
        stopped.Interrupt();
        const auto r = stopped.Run(sql, {{"input", input}}, mode);
        Check(!r.ok && r.cancelled && !r.table && r.plan.empty(), "stop before SQL input registration");
    }
    {
        // Hold the first job until the caller has cancelled and replaced it.
        // The timeout bounds a regression to joining on the submitting thread.
        using namespace std::chrono_literals;
        std::promise<void> started, release;
        auto gate = release.get_future();
        std::promise<bool> cancelled, latest;
        std::atomic<int> stale_runs{0};
        cyxwiz::SqlPreviewWorker worker;
        worker.Submit([&](cyxwiz::SqlTransform& active) noexcept {
            started.set_value();
            bool stopped = false;
            if (gate.wait_for(5s) == std::future_status::ready) {
                const auto r = active.Run(sql, {{"input", input}});
                stopped = r.cancelled;
            }
            cancelled.set_value(stopped);
        });
        Check(started.get_future().wait_for(5s) == std::future_status::ready, "preview worker started");
        const auto start = std::chrono::steady_clock::now();
        worker.Submit([&](cyxwiz::SqlTransform&) noexcept { ++stale_runs; });
        worker.Cancel();
        worker.Submit([&](cyxwiz::SqlTransform&) noexcept { ++stale_runs; });
        worker.Submit([&](cyxwiz::SqlTransform& active) noexcept {
            const auto r = active.Run(cyxwiz::sqlstep::PartCountsQuery(sql, outline), {{"input", input}});
            latest.set_value(r.ok && r.table && r.table->num_rows() == 3);
        });
        const auto elapsed = std::chrono::steady_clock::now() - start;
        release.set_value();
        Check(cancelled.get_future().get(), "replacing a preview does not wait for its worker");
        auto result = latest.get_future();
        Check(result.wait_for(10s) == std::future_status::ready && result.get() && stale_runs == 0,
              "only the latest queued SQL count runs on a fresh connection");
        std::cout << "SQL preview cancel and replace while worker held: "
                  << std::chrono::duration<double, std::micro>(elapsed).count() << " us\n";
    }
    cyxwiz::SqlTransform transform;
    const auto through_a = transform.Run(cyxwiz::sqlstep::QueryThroughPart(sql, outline, 0), {{"input", input}});
    Check(through_a.ok && through_a.table->num_rows() == 3, "run to part a: " + through_a.error);
    const auto whole = transform.Run(cyxwiz::sqlstep::QueryThroughPart(sql, outline, 2), {{"input", input}});
    Check(whole.ok && whole.table->num_rows() == 2, "run to result is the whole query: " + whole.error);
    const auto counts = transform.Run(cyxwiz::sqlstep::PartCountsQuery(sql, outline), {{"input", input}});
    Check(counts.ok, "part counts query: " + counts.error);
    if (counts.ok) {
        const auto parts = std::static_pointer_cast<arrow::StringArray>(counts.table->GetColumnByName("part")->chunk(0));
        const auto rows = std::static_pointer_cast<arrow::Int64Array>(counts.table->GetColumnByName("row_count")->chunk(0));
        Check(counts.table->num_rows() == 3 && parts->GetString(0) == "a" && rows->Value(0) == 3 &&
                  parts->GetString(1) == "b" && rows->Value(1) == 2 && parts->GetString(2) == "result" &&
                  rows->Value(2) == 2,
              "rows after each part: a 3, b 2, result 2");
    }
    // Rows a part removed: b drops id 4 from a.
    const auto removed = transform.Run(cyxwiz::sqlstep::RemovedRowsQuery(sql, outline, 1), {{"input", input}});
    Check(removed.ok && removed.table->num_rows() == 1, "b removed one row from a: " + removed.error);
    // Check binds without running; a wrong column is reported with its line.
    const auto checked = transform.Run(sql, {{"input", input}}, cyxwiz::SqlRunMode::Check);
    Check(checked.ok && !checked.table, "check passes without a result table: " + checked.error);
    const auto wrong = transform.Run("SELECT id,\n nothing FROM input", {{"input", input}}, cyxwiz::SqlRunMode::Check);
    Check(!wrong.ok && wrong.error.find("nothing") != std::string::npos, "check names the unknown column: " + wrong.error);
    Check(cyxwiz::sqlstep::ErrorLine(wrong.error) == 2, "the error points at line 2: " + wrong.error);
    // A parse error reads as text, not DuckDB's JSON, and keeps its line.
    const auto typo = transform.Run("SELECT id\nFORM input", {{"input", input}}, cyxwiz::SqlRunMode::Check);
    Check(!typo.ok && typo.error.find("syntax error") != std::string::npos &&
              typo.error.find("exception_type") == std::string::npos,
          "a parse error is readable: " + typo.error);
    Check(cyxwiz::sqlstep::ErrorLine(typo.error) == 2, "the parse error points at line 2: " + typo.error);
    // Explain plans without running and refuses what Run refuses.
    const auto plan = transform.Run(sql, {{"input", input}}, cyxwiz::SqlRunMode::Explain);
    Check(plan.ok && plan.plan.find("SEQ_SCAN") != std::string::npos && plan.plan.find("id>1") != std::string::npos &&
              plan.plan_text.find("SEQ_SCAN") != std::string::npos,
          "explain gives a JSON plan with the scan and its filter, and its text: " + plan.plan);
    {
        auto estimate = cyxwiz::sqlplan::ParsePlanJson(plan.plan);
        Check(estimate.error.empty() && !estimate.timed && !estimate.ops.empty(), "the estimate plan reads: " + estimate.error);
        const auto timed = transform.Run(sql, {{"input", input}}, cyxwiz::SqlRunMode::Profile);
        Check(timed.ok, "a timed run: " + timed.error);
        auto profile = cyxwiz::sqlplan::ParsePlanJson(timed.plan);
        cyxwiz::sqlplan::ExplainPlan(profile, sql, outline);
        Check(profile.timed && profile.rows_out == 2 && profile.slowest >= 0, "the timed plan has rows and times");
        bool scan_part = false;
        for (const auto& op : profile.ops) {
            scan_part = scan_part || (op.name == "SEQ_SCAN" && !op.parts.empty() && op.parts.front() == "a");
        }
        Check(scan_part, "the input scan belongs to part a");
    }
    const auto copy = transform.Run("COPY input TO 'x.csv'", {{"input", input}}, cyxwiz::SqlRunMode::Explain);
    Check(!copy.ok, "explain refuses a statement that is not a SELECT");
    // Column profile of the whole result.
    const auto profile = cyxwiz::ProfileArrow(whole.table);
    Check(profile.ok() && profile.columns.size() == 2, "profile: " + profile.error);
    const auto& id = profile.columns[0];
    const auto& word = profile.columns[1];
    Check(id.numeric && id.min == 2 && id.max == 3 && id.median == 2.5 && word.facts.distinct == 2 &&
              word.facts.non_null == word.facts.distinct,
          "profile: id 2..3 median 2.5, word 2 distinct");
    std::cout << "SQL part queries passed\n";
}

void CheckGuidedOperations() {
    // TOFIX146 step 5: every guided operation's SQL runs in the step's
    // read-only DuckDB and does what its summary says.
    using json = nlohmann::json;
    const auto strings = [](std::vector<std::string> values) {
        arrow::StringBuilder b;
        for (const auto& v : values) Check(b.Append(v).ok(), "string");
        std::shared_ptr<arrow::Array> a;
        Check(b.Finish(&a).ok(), "finish");
        return a;
    };
    const auto ints = [](std::vector<int64_t> values) {
        arrow::Int64Builder b;
        for (const auto v : values) Check(b.Append(v).ok(), "int");
        std::shared_ptr<arrow::Array> a;
        Check(b.Finish(&a).ok(), "finish");
        return a;
    };
    auto sermons = arrow::Table::Make(
        arrow::schema({arrow::field("sermon_id", arrow::utf8()), arrow::field("title", arrow::utf8()),
                       arrow::field("book_code", arrow::utf8()), arrow::field("chapter", arrow::int64()),
                       arrow::field("text", arrow::utf8()), arrow::field("word_count", arrow::int64()),
                       arrow::field("split", arrow::utf8())}),
        {strings({"S1", "S2", "S3", "S4", "S5"}),
         strings({"The Immutability of God", "The Remembrance of Christ", "Two Coverings", "Sons of Jacob", "The Sin of Unbelief"}),
         strings({"MAL", "1CO", "PRO", "MAL", "2KI"}), ints({3, 11, 38, 3, 7}),
         strings({"First para _italic_ [1].\n\nSecond para.\n\n\nThird", "One\r\n\r\nTwo", "START body END tail", "Only one", "A. B! C?"}),
         ints({6459, 4000, 7000, 5200, 6000}), strings({"unassigned", "unassigned", "unassigned", "unassigned", "unassigned"})});
    auto manifest = arrow::Table::Make(
        arrow::schema({arrow::field("partition_document_id", arrow::utf8()), arrow::field("split", arrow::utf8())}),
        {strings({"MAL 3:1", "1CO 11:1", "2KI 7:1"}), strings({"train", "validation", "test"})});

    cyxwiz::guided::Context context;
    context.inputs = {"sermons", "manifest"};
    for (const auto& table : {std::make_pair(std::string("sermons"), sermons), std::make_pair(std::string("manifest"), manifest)}) {
        for (const auto& field : table.second->schema()->fields()) {
            context.columns[table.first].push_back(field->name());
            if (arrow::is_integer(field->type()->id())) context.whole_number_columns.insert(field->name());
        }
    }
    cyxwiz::SqlTransform transform;
    const auto run = [&](const cyxwiz::guided::GuidedStep& step) {
        const auto generated = cyxwiz::guided::GenerateSql(step, context);
        Check(generated.ok, "guided step generates");
        return transform.Run(generated.sql, {{"sermons", sermons}, {"manifest", manifest}});
    };
    const auto one = [&](const char* type, json params) {
        cyxwiz::guided::GuidedStep step;
        step.ops.push_back({type, true, std::move(params)});
        const auto result = run(step);
        Check(result.ok, std::string(type) + " runs: " + result.error);
        return result.table;
    };
    const auto cell = [](const std::shared_ptr<arrow::Table>& table, const char* column, int64_t row) {
        auto scalar = table->GetColumnByName(column)->GetScalar(row);
        return scalar.ok() && (*scalar)->is_valid ? (*scalar)->ToString() : std::string("<null>");
    };

    // Board 3's example: look up the chapter's split, keep matched long
    // sermons, choose and rename columns, check.
    {
        cyxwiz::guided::GuidedStep step;
        step.ops.push_back({"look_up", true, {{"table", "manifest"},
                            {"key", json::array({{{"kind", "column"}, {"value", "book_code"}}, {{"kind", "text"}, {"value", " "}},
                                                 {{"kind", "column"}, {"value", "chapter"}}, {{"kind", "text"}, {"value", ":1"}}})},
                            {"other_key", "partition_document_id"},
                            {"bring", json::array({{{"column", "split"}, {"as", "chapter_split"}}})}, {"no_match", "keep"}}});
        step.ops.push_back({"keep_rows", true, {{"match", "all"}, {"conditions", json::array({
                            {{"column", "chapter_split"}, {"op", "is not empty"}, {"value", ""}},
                            {{"column", "word_count"}, {"op", "at least"}, {"value", "5000"}}})}}});
        step.ops.push_back({"choose_columns", true, {{"columns", json::array({
                            {{"name", "sermon_id"}, {"keep", true}}, {{"name", "word_count"}, {"keep", true}},
                            {{"name", "split"}, {"keep", false}}, {{"name", "chapter_split"}, {"keep", true}, {"rename", "split"}}})}}});
        step.ops.push_back({"add_checks", true, {{"checks", json::array({
                            {{"kind", "allowed_values"}, {"column", "split"}, {"values", "train, validation, test"}},
                            {{"kind", "unique"}, {"column", "sermon_id"}}, {{"kind", "row_count"}, {"exact", "3"}}})}}});
        const auto result = run(step);
        Check(result.ok && result.table->num_rows() == 3 && result.table->num_columns() == 3,
              "board 3 example: 3 rows x 3 columns: " + result.error);
        if (result.ok) {
            Check(cell(result.table, "sermon_id", 0) == "S1" && cell(result.table, "split", 0) == "train" &&
                      cell(result.table, "sermon_id", 2) == "S5" && cell(result.table, "split", 2) == "test",
                  "matched splits");
        }
        // Rows after each operation, as the Workbench counts them.
        const auto generated = cyxwiz::guided::GenerateSql(step, context);
        const auto outline = cyxwiz::sqlstep::OutlineSqlQuery(generated.sql);
        const auto counts = transform.Run(cyxwiz::sqlstep::PartCountsQuery(generated.sql, outline), {{"sermons", sermons}, {"manifest", manifest}});
        Check(counts.ok && counts.table->num_rows() == 5, "rows after each operation: " + counts.error);
        if (counts.ok) {
            const auto rows = std::static_pointer_cast<arrow::Int64Array>(counts.table->GetColumnByName("row_count")->chunk(0));
            Check(rows->Value(0) == 5 && rows->Value(1) == 3 && rows->Value(4) == 3, "5 looked up, 3 kept, 3 out");
        }
        // A failing check stops the step with its message.
        step.ops[3].params["checks"][2]["exact"] = "4";
        const auto failing = run(step);
        Check(!failing.ok && failing.error.find("expected exactly 4 rows, found 3") != std::string::npos,
              "a failing check stops the step: " + failing.error);
        step.ops[0].params["no_match"] = "stop";
        step.ops[3].params["checks"][2]["exact"] = "3";
        const auto stopped = run(step);
        Check(!stopped.ok && stopped.error.find("1 row(s) have no match in manifest; the first is PRO 38:1") != std::string::npos,
              "no match stops the step and names the key: " + stopped.error);
    }

    // Every operation on its own.
    auto t = one("keep_rows", {{"match", "any"}, {"conditions", json::array({{{"column", "book_code"}, {"op", "is one of"}, {"value", "MAL, PRO"}},
                                                                              {{"column", "title"}, {"op", "starts with"}, {"value", "The Sin"}}})}});
    Check(t && t->num_rows() == 4, "keep rows (any): 4");
    t = one("remove_duplicates", {{"columns", json::array({"book_code"})}});
    Check(t && t->num_rows() == 4 && cell(t, "sermon_id", 3) == "S5", "remove duplicates by book keeps the first: 4");
    t = one("sort_rows", {{"keys", json::array({{{"column", "word_count"}, {"descending", true}}})}});
    Check(t && cell(t, "sermon_id", 0) == "S3", "sort high to low");
    t = one("keep_first", {{"mode", "first"}, {"count", "2"}});
    Check(t && t->num_rows() == 2, "first 2");
    t = one("keep_first", {{"mode", "sample"}, {"count", "2"}});
    Check(t && t->num_rows() == 2, "sample 2");
    t = one("keep_first", {{"mode", "every"}, {"count", "2"}});
    Check(t && t->num_rows() == 3 && cell(t, "sermon_id", 1) == "S3", "every 2nd: S1, S3, S5");
    t = one("add_column", {{"name", "words"}, {"formula", "word count"}, {"column", "title"}});
    Check(t && cell(t, "words", 0) == "4", "word count of a title");
    t = one("add_column", {{"name", "thousands"}, {"formula", "arithmetic"}, {"column", "word_count"}, {"operator", "/"}, {"value", "1000"}});
    Check(t && cell(t, "thousands", 0).rfind("6.459", 0) == 0, "arithmetic: " + (t ? cell(t, "thousands", 0) : std::string()));
    t = one("add_column", {{"name", "long"}, {"formula", "condition"}, {"condition", {{"column", "word_count"}, {"op", "at least"}, {"value", "6000"}}},
                           {"then", "long"}, {"else", "short"}});
    Check(t && cell(t, "long", 0) == "long" && cell(t, "long", 1) == "short", "condition column");
    t = one("change_type", {{"column", "chapter"}, {"to", "text"}, {"on_error", "empty"}});
    Check(t && t->schema()->GetFieldByName("chapter")->type()->id() == arrow::Type::STRING, "change type to text");
    t = one("split_merge", {{"mode", "split"}, {"column", "title"}, {"separator", " "}, {"names", json::array({"first_word", "second_word"})}});
    Check(t && cell(t, "second_word", 0) == "Immutability", "split a column");
    t = one("split_merge", {{"mode", "merge"}, {"columns", json::array({"book_code", "chapter"})}, {"separator", " "}, {"name", "ref"}});
    Check(t && cell(t, "ref", 0) == "MAL 3", "merge columns");
    t = one("clean_text", {{"column", "text"}, {"trim", true}, {"collapse_spaces", true}, {"remove_markup", true}, {"remove_footnote_marks", true}, {"case", "unchanged"}});
    Check(t && cell(t, "text", 0) == "First para italic. Second para. Third", "clean text: " + (t ? cell(t, "text", 0) : std::string()));
    t = one("find_replace", {{"column", "title"}, {"find", "the"}, {"replace", "a"}, {"pattern", false}, {"match_case", false}});
    Check(t && cell(t, "title", 0) == "a Immutability of God", "find and replace, any case");
    t = one("keep_between", {{"column", "text"}, {"start", "START"}, {"end", "END"}, {"keep_markers", false}, {"if_missing", "keep"}});
    Check(t && cell(t, "text", 2) == " body " && cell(t, "text", 3) == "Only one", "keep between markers; rows without them kept");
    t = one("split_into_rows", {{"column", "text"}, {"by", "paragraphs"}, {"index_name", "text_index"}, {"drop_empty", true}});
    Check(t && t->num_rows() == 8 && cell(t, "text_index", 2) == "3" && cell(t, "text", 3) == "One",
          "split into paragraphs, Windows line breaks too: 3 + 2 + 1 + 1 + 1");
    t = one("split_into_rows", {{"column", "text"}, {"by", "sentences"}, {"index_name", "n"}, {"drop_empty", true}});
    Check(t && t->num_rows() >= 9, "split into sentences");
    t = one("extract_pattern", {{"column", "sermon_id"}, {"pattern", "[0-9]+"}, {"group", "0"}, {"name", "number"}});
    Check(t && cell(t, "number", 4) == "5", "extract a number");
    t = one("append_rows", {{"table", "manifest"}});
    Check(t && t->num_rows() == 8, "append rows by name: 5 + 3");
    t = one("group_summarise", {{"by", json::array({"book_code"})}, {"measures", json::array({{{"function", "count"}},
                                {{"function", "sum"}, {"column", "word_count"}, {"name", "words"}},
                                {{"function", "join text"}, {"column", "sermon_id"}, {"separator", "+"}, {"name", "ids"}}})}});
    Check(t && t->num_rows() == 4, "group by book: 4 groups");
    t = one("pivot_unpivot", {{"mode", "pivot"}, {"names_from", "book_code"}, {"values", "MAL, 1CO, PRO, 2KI"}, {"values_from", "word_count"}, {"function", "sum"}, {"group_by", json::array()}});
    Check(t && t->num_rows() == 1 && t->schema()->GetFieldByName("MAL") != nullptr, "pivot: a column per book");
    t = one("pivot_unpivot", {{"mode", "unpivot"}, {"columns", json::array({"chapter", "word_count"})}, {"name_column", "measure"}, {"value_column", "amount"}});
    Check(t && t->num_rows() == 10, "unpivot two columns: 10 rows");
    t = one("assign_split", {{"key", json::array({"sermon_id"})}, {"train", "60"}, {"validation", "20"}, {"test", "20"}, {"salt", "v1"}, {"name", "split"}});
    bool valid = t != nullptr;
    for (int64_t r = 0; t && r < t->num_rows(); ++r) {
        const std::string s = cell(t, "split", r);
        valid = valid && (s == "train" || s == "validation" || s == "test");
    }
    Check(valid && t->num_columns() == 7, "assign split replaces the split column with train/validation/test");
    const auto again = one("assign_split", {{"key", json::array({"sermon_id"})}, {"train", "60"}, {"validation", "20"}, {"test", "20"}, {"salt", "v1"}, {"name", "split"}});
    Check(t && again && t->Equals(*again), "the split is stable");
    t = one("number_rows", {{"name", "n"}, {"partition_by", json::array({"book_code"})}, {"order_by", json::array({{{"column", "word_count"}, {"descending", true}}})}});
    Check(t && t->num_rows() == 5, "number rows within books");

    // Data Studio > Missing > Drop these rows on a column that holds NaN: the
    // step drops the NaN rows, of either sign, with the empty one.
    {
        arrow::DoubleBuilder values;
        const double not_a_number = std::numeric_limits<double>::quiet_NaN();
        for (const double v : {1.0, not_a_number, std::copysign(not_a_number, -1.0), 5.0}) Check(values.Append(v).ok(), "reading");
        Check(values.AppendNull().ok(), "empty reading");
        std::shared_ptr<arrow::Array> a;
        Check(values.Finish(&a).ok(), "finish");
        const auto readings = arrow::Table::Make(arrow::schema({arrow::field("reading", arrow::float64())}), {a});
        cyxwiz::guided::Context reading;
        reading.inputs = {"input"};
        reading.columns["input"] = {"reading"};
        const auto generated = cyxwiz::guided::GenerateSql(cyxwiz::explore_view::KeepRowsWithValue("reading", {}, true), reading);
        const auto kept = transform.Run(generated.sql, {{"input", readings}});
        Check(kept.ok && kept.table->num_rows() == 2 && cell(kept.table, "reading", 0).rfind("1", 0) == 0 &&
                  cell(kept.table, "reading", 1).rfind("5", 0) == 0,
              "Drop these rows drops NaN and the empty row: " + kept.error);
    }
    std::cout << "Guided operations passed\n";
}

void CheckNodeRunFacts() {
    // TOFIX146: each node's latest run facts (rows, columns, time, outcome)
    // for the SQL step Properties and Workbench.
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "cyxwiz_node_run_facts";
    fs::create_directories(dir);
    const auto csv = dir / "rows.csv";
    { std::ofstream file(csv); file << "id,word\n1,alpha\n2,beta\n3,gamma\n4,delta\n"; }
    auto graph = [&](const std::string& expected) {
        return R"({"nodes":[{"id":93101,"type":"DataInput","name":"Rows","parameters":{"source_type":"file","type":"csv","has_header":"true","file_path":")" +
            JsonEscapePath(csv.string()) +
            R"("}},{"id":93102,"type":"SQLQuery","name":"Long words","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT id, word, length(word) AS letters FROM input WHERE length(word) >= 5"}},)"
            R"({"id":93103,"type":"RowCountCheck","name":"Check: long words","parameters":{"check_name":"long words","expected_rows":")" + expected +
            R"(","count_column":"letters","count_value":"5","on_failure":"stop"}}],"links":[{"start_node":93101,"end_node":93102},{"start_node":93102,"end_node":93103}]})";
    };
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(graph("3")), "run facts pipeline: " + executor.GetLastError());
    const auto facts = executor.GetNodeRunFacts();
    Check(facts.count(93101) && facts.count(93102) && facts.count(93103), "facts for every executed node");
    const auto& sql = facts.at(93102);
    Check(sql.output_dataset == "ds_sql_93102", "SQL step output dataset: " + sql.output_dataset);
    Check(sql.rows == 3 && sql.columns == 3, "SQL step rows/columns: " + std::to_string(sql.rows) + "x" + std::to_string(sql.columns));
    Check(sql.seconds >= 0.0 && sql.finished_at.size() == 8 && sql.error.empty(), "SQL step time and clock");
    Check(facts.at(93101).rows == 4, "Data Input rows");
    const auto& check = facts.at(93103);
    Check(check.outcome == "passed: 3 rows where letters = '5' (expected exactly 3)", "check outcome: " + check.outcome);
    Check(check.rows == 3, "check passes its rows through");

    cyxwiz::PipelineExecutor failing;
    Check(!failing.ExecutePipeline(graph("2")), "a failing check stops the run");
    const auto failed = failing.GetNodeRunFacts();
    Check(failed.count(93103) && failed.at(93103).error.find("'long words' failed") != std::string::npos,
          "the failing check records its error: " + (failed.count(93103) ? failed.at(93103).error : std::string("none")));
    Check(failed.count(93102) && failed.at(93102).rows == 3, "nodes before the failure keep their facts");
    Check(sql.completion_id > 0 && check.completion_id > sql.completion_id &&
              failed.at(93103).completion_id > check.completion_id, "new results advance across executors");
    failing.ReleaseNodes({93102});
    const auto partial = failing.GetNodeRunFacts();
    Check(!partial.count(93102) && partial.count(93103), "releasing a node drops only its facts");
    failing.ReleaseAll();
    Check(failing.GetNodeRunFacts().empty(), "a graph reset drops failed node facts too");
    fs::remove_all(dir);
    std::cout << "Node run facts passed\n";
}

void CheckSiblingBranchesRunAtOnce() {
    // TOFIX157 A2: two branches from one Data Input run at the same time; a
    // failing branch stops the run with its own error, and its sibling still
    // reports how it ended.
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "cyxwiz_sibling_branches";
    fs::create_directories(dir);
    const auto csv = dir / "rows.csv";
    {
        std::ofstream file(csv);
        file << "id\n";
        for (int i = 0; i < 20000; ++i) file << i << "\n";
    }
    const std::string slow = "SELECT CAST(sum(hash(id * r.range) % 1000) AS BIGINT) AS s FROM input, range(4000) r";
    auto graph = [&](const std::string& second_query) {
        return R"({"nodes":[{"id":95101,"type":"DataInput","name":"Rows","parameters":{"source_type":"file","type":"csv","has_header":"true","file_path":")" +
            JsonEscapePath(csv.string()) +
            R"("}},{"id":95102,"type":"SQLQuery","name":"Left","parameters":{"sql_contract_version":"1","input_alias":"input","query":")" + slow +
            R"("}},{"id":95103,"type":"SQLQuery","name":"Right","parameters":{"sql_contract_version":"1","input_alias":"input","query":")" + second_query +
            R"("}}],"links":[{"start_node":95101,"end_node":95102},{"start_node":95101,"end_node":95103}]})";
    };
    struct Seen {
        std::mutex mutex;
        std::map<int, std::pair<std::chrono::steady_clock::time_point, std::chrono::steady_clock::time_point>> spans;
        std::map<int, cyxwiz::PipelineNodeExecutionEvent> last;
    };
    auto watch = [](cyxwiz::PipelineExecutor& executor, Seen& seen) {
        executor.SetNodeExecutionCallback([&seen](int id, cyxwiz::PipelineNodeExecutionEvent event, const std::string&) {
            std::lock_guard<std::mutex> lock(seen.mutex);
            const auto now = std::chrono::steady_clock::now();
            if (event == cyxwiz::PipelineNodeExecutionEvent::Executing) seen.spans[id].first = now;
            if (event == cyxwiz::PipelineNodeExecutionEvent::Completed || event == cyxwiz::PipelineNodeExecutionEvent::Error)
                seen.spans[id].second = now;
            seen.last[id] = event;
        });
    };

    Seen both;
    cyxwiz::PipelineExecutor executor;
    watch(executor, both);
    const bool ran = executor.ExecutePipeline(graph(slow));
    Check(ran, "two sibling branches: " + executor.GetLastError());
    const auto& left = both.spans[95102];
    const auto& right = both.spans[95103];
    Check(std::max(left.first, right.first) < std::min(left.second, right.second),
          "the sibling branches overlap in time");
    const auto facts = executor.GetNodeRunFacts();
    Check(facts.count(95102) && facts.at(95102).rows == 1 && facts.count(95103) && facts.at(95103).rows == 1,
          "each branch has its result");

    Seen failing_seen;
    cyxwiz::PipelineExecutor failing;
    watch(failing, failing_seen);
    Check(!failing.ExecutePipeline(graph("SELECT no_such_column FROM input")), "a failing branch stops the run");
    Check(failing.GetLastError().find("no_such_column") != std::string::npos,
          "the run's error is the failing branch's: " + failing.GetLastError());
    Check(failing_seen.last[95102] == cyxwiz::PipelineNodeExecutionEvent::Completed &&
              failing_seen.last[95103] == cyxwiz::PipelineNodeExecutionEvent::Error,
          "the sibling still reports how it ended");
    fs::remove_all(dir);
    std::cout << "Sibling branches run at once passed\n";
}

void CheckLazyEvaluation() {
    // TOFIX154 item 10: an executor kept between runs reuses an unchanged
    // node's result; a changed parameter or source file reruns that node and
    // everything below it; a node that writes a file always runs.
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "cyxwiz_lazy_evaluation";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto csv = dir / "rows.csv";
    { std::ofstream file(csv); file << "id,word\n1,alpha\n2,beta\n3,gamma\n"; }
    auto graph = [&](const std::string& min_letters) {
        return R"({"nodes":[{"id":94101,"type":"DataInput","name":"Rows","parameters":{"source_type":"file","type":"csv","has_header":"true","file_path":")" +
            JsonEscapePath(csv.string()) +
            R"("}},{"id":94102,"type":"SQLQuery","name":"Long","parameters":{"sql_contract_version":"1","input_alias":"input","query":"SELECT id, word FROM input WHERE length(word) >= )" +
            min_letters + R"("}},{"id":94103,"type":"ExportCSV","name":"Export","parameters":{"file_path":")" +
            JsonEscapePath((dir / "out.csv").string()) +
            R"("}}],"links":[{"start_node":94101,"end_node":94102},{"start_node":94102,"end_node":94103}]})";
    };
    cyxwiz::PipelineExecutor executor;
    std::set<int> executed;
    executor.SetNodeExecutionCallback([&executed](int id, cyxwiz::PipelineNodeExecutionEvent event, const std::string&) {
        if (event == cyxwiz::PipelineNodeExecutionEvent::Executing) executed.insert(id);
    });
    auto run = [&](const std::string& min_letters) {
        executed.clear();
        Check(executor.ExecutePipeline(graph(min_letters)), "lazy run: " + executor.GetLastError());
        return executed;
    };
    Check(run("5") == std::set<int>{94101, 94102, 94103}, "the first run executes every node");
    const auto first_sql = executor.GetNodeRunFacts().at(94102).completion_id;
    Check(run("5") == std::set<int>{94103}, "an unchanged rerun executes only the export (it writes a file)");
    Check(executor.GetNodeRunFacts().at(94102).completion_id == first_sql, "a cache hit preserves the result stamp");
    Check(executor.GetNodeRunFacts().at(94102).rows == 2, "the reused SQL step keeps its facts");
    Check(run("4") == std::set<int>{94102, 94103}, "a changed parameter reruns that step and below");
    Check(executor.GetNodeRunFacts().at(94102).rows == 3, "the rerun step has its new rows");
    Check(executor.GetNodeRunFacts().at(94102).completion_id > first_sql, "a recomputed result advances the stamp");
    { std::ofstream file(csv, std::ios::app); file << "4,delta\n"; }
    Check(run("4") == std::set<int>{94101, 94102, 94103}, "an edited source file reruns everything");
    Check(executor.GetNodeRunFacts().at(94102).rows == 4, "the rerun reads the edited file");
    for (int id : {94101, 94102}) cyxwiz::DataRegistry::Instance().UnregisterTabularDataset(
        id == 94101 ? "ds_datainput_94101" : "ds_sql_94102");
    Check(run("4") == std::set<int>{94101, 94102, 94103}, "a result that is gone is computed again");
    // The kept executor reopens DuckDB when the data budget changes.
    {
        cyxwiz::DuckDBConnector connector;
        Check(connector.MatchesDataBudget(), "a new DuckDB connection matches the data budget");
        cyxwiz::SetDataBudgetBytes(512ULL << 20);
        Check(!connector.MatchesDataBudget(), "a changed data budget no longer matches");
        Check(run("5") == std::set<int>{94102, 94103}, "a run after a budget change works");
        cyxwiz::SetDataBudgetBytes(0);
    }
    fs::remove_all(dir);
    std::cout << "Lazy evaluation passed\n";
}

// TOFIX154: a unique check on a table on disk runs as one DuckDB GROUP BY
// (it needs every key, so it does not stream): the same verdict as in
// memory, and the file passes through uncopied.
void CheckUniqueOnDisk() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "cyxwiz_unique_on_disk";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto file = dir / "keys.parquet";
    {
        arrow::Int64Builder ids, keys;
        arrow::StringBuilder names;
        for (int64_t i = 0; i < 1000; ++i) {
            Check(ids.Append(i).ok() && keys.Append(i % 400).ok() && names.Append("n" + std::to_string(i % 400)).ok(),
                  "unique fixture values");
        }
        auto table = arrow::Table::Make(arrow::schema({arrow::field("id", arrow::int64()),
                                                       arrow::field("key", arrow::int64()),
                                                       arrow::field("name", arrow::utf8())}),
                                        {ids.Finish().ValueOrDie(), keys.Finish().ValueOrDie(),
                                         names.Finish().ValueOrDie()});
        auto out = arrow::io::FileOutputStream::Open(file.string()).ValueOrDie();
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 100).ok() && out->Close().ok(),
              "unique fixture written in row groups of 100");
    }
    auto graph = [&](bool disk, const std::string& columns) {
        return std::string(R"({"nodes":[{"id":95301,"type":"DataInput","name":"Keys","parameters":{"source_type":"file","type":"parquet","force_disk_backed":")") +
            (disk ? "true" : "false") + R"(","file_path":")" + JsonEscapePath(file.string()) +
            R"("}},{"id":95302,"type":"RowCountCheck","name":"Unique","parameters":{"check":"unique","check_name":"keys","columns":")" +
            columns + R"("}}],"links":[{"start_node":95301,"end_node":95302}]})";
    };
    auto& registry = cyxwiz::DataRegistry::Instance();
    for (const bool disk : {false, true}) {
        const std::string where = disk ? "on disk" : "in memory";
        if (disk) cyxwiz::SetDataBudgetBytes(1);
        {
            cyxwiz::PipelineExecutor executor;
            Check(executor.ExecutePipeline(graph(disk, "id")), "unique id passes " + where + ": " + executor.GetLastError());
            const auto facts = executor.GetNodeRunFacts();
            Check(facts.at(95302).outcome == "passed: id unique in 1000 rows",
                  "unique id outcome " + where + ": " + facts.at(95302).outcome);
            const auto output = facts.at(95302).output_dataset;
            if (disk) {
                const auto passed = registry.GetParquetBackedDataset(output);
                Check(passed && passed->GetNumRows() == 1000 && passed->GetFilePath() == file.string(),
                      "on disk the check passes the same file through");
            } else {
                const auto passed = registry.GetArrowDataset(output);
                Check(passed && passed->GetNumRows() == 1000, "in memory the check passes the table through");
            }
            registry.UnregisterTabularDataset(output);
        }
        for (const std::string columns : {"key", "key,name"}) {
            cyxwiz::PipelineExecutor executor;
            Check(!executor.ExecutePipeline(graph(disk, columns)), "repeated " + columns + " fails " + where);
            const auto error = executor.GetLastError();
            const std::string what = columns == "key" ? "key" : "key, name";
            Check(error.find("'keys' failed: " + what + " repeats in 600 row(s)") != std::string::npos,
                  "repeated " + columns + " " + where + " gives the count: " + error);
        }
        registry.UnregisterTabularDataset("ds_datainput_95301");
        cyxwiz::SetDataBudgetBytes(0);
    }
    // The pivot step's "Find values" on a table on disk: the first distinct
    // values, a row group at a time, stopping once it has them.
    {
        const auto keys = cyxwiz::ParquetBackedDataset::Open(file.string(), "find_values");
        Check(keys != nullptr, "the key file opens");
        const auto names = keys->FirstDistinctValues("name", 50);
        Check(names.size() == 50 && names.front() == "n0" && names.back() == "n49",
              "the first 50 names in file order");
        Check(keys->FirstDistinctValues("key", 500).size() == 400, "every distinct key when fewer than asked");
        Check(keys->FirstDistinctValues("missing", 5).empty(), "a missing column gives none");
    }
    fs::remove_all(dir);
    std::cout << "Unique on disk passed\n";
}

void CheckStreamingScaler() {
    // TOFIX154 step 4: StandardScaler over a Parquet file of 10 row groups,
    // streamed (input on disk, tiny budget) and in memory: the same output.
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "cyxwiz_streaming_scaler";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto file = dir / "values.parquet";
    {
        arrow::Int64Builder ids;
        arrow::DoubleBuilder values;
        for (int64_t i = 0; i < 1000; ++i) {
            Check(ids.Append(i).ok() && values.Append(i * 0.37 + std::sin(static_cast<double>(i)) * 5.0).ok(),
                  "streaming fixture values");
        }
        auto table = arrow::Table::Make(arrow::schema({arrow::field("id", arrow::int64()),
                                                       arrow::field("value", arrow::float64())}),
                                        {ids.Finish().ValueOrDie(), values.Finish().ValueOrDie()});
        auto out = arrow::io::FileOutputStream::Open(file.string()).ValueOrDie();
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 100).ok() && out->Close().ok(),
              "streaming fixture written in row groups of 100");
    }
    auto graph = [&](const std::string& scaler, bool disk) {
        return std::string(R"({"nodes":[{"id":95101,"type":"DataInput","name":"Values","parameters":{"source_type":"file","type":"parquet","force_disk_backed":")") +
            (disk ? "true" : "false") + R"(","file_path":")" + JsonEscapePath(file.string()) +
            R"("}},{"id":95102,"type":")" + scaler + R"(","name":"Scale","parameters":{"columns":"value"}}],"links":[{"start_node":95101,"end_node":95102}]})";
    };
    auto scaled = [&](const std::string& scaler, bool disk) {
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(graph(scaler, disk)), scaler + " run (" + (disk ? "disk" : "memory") +
                                                                 "): " + executor.GetLastError());
        const auto output = executor.GetNodeRunFacts().at(95102).output_dataset;
        auto& registry = cyxwiz::DataRegistry::Instance();
        std::shared_ptr<arrow::Table> table;
        if (auto memory = registry.GetArrowDataset(output)) table = memory->GetArrowTable();
        else if (auto stored = registry.GetParquetBackedDataset(output)) table = stored->ReadAll();
        Check(table && table->num_rows() == 1000, "scaler output has every row");
        std::vector<double> values;
        for (const auto& chunk : table->GetColumnByName("value")->chunks()) {
            if (chunk->type_id() == arrow::Type::FLOAT) {  // the scaler writes float32
                const auto floats = std::static_pointer_cast<arrow::FloatArray>(chunk);
                values.insert(values.end(), floats->raw_values(), floats->raw_values() + floats->length());
            } else {
                const auto doubles = std::static_pointer_cast<arrow::DoubleArray>(chunk);
                values.insert(values.end(), doubles->raw_values(), doubles->raw_values() + doubles->length());
            }
        }
        registry.UnregisterTabularDataset(output);
        registry.UnregisterTabularDataset("ds_datainput_95101");
        return values;
    };
    for (const std::string scaler : {"StandardScaler", "MinMaxScaler"}) {
        const auto in_memory = scaled(scaler, false);
        cyxwiz::SetDataBudgetBytes(1);
        const auto streamed = scaled(scaler, true);
        cyxwiz::SetDataBudgetBytes(0);
        double worst = 0.0;
        for (size_t i = 0; i < in_memory.size(); ++i) worst = std::max(worst, std::abs(in_memory[i] - streamed[i]));
        Check(worst < 1e-6, "streamed and in-memory " + scaler + " agree (max difference " + std::to_string(worst) + ")");
    }

    // LogTransform (row by row) then a row-count check (passes its input
    // through): streamed and in memory give the same rows and outcome.
    auto log_graph = [&](bool disk, const std::string& expected) {
        return std::string(R"({"nodes":[{"id":95201,"type":"DataInput","name":"Values","parameters":{"source_type":"file","type":"parquet","force_disk_backed":")") +
            (disk ? "true" : "false") + R"(","file_path":")" + JsonEscapePath(file.string()) +
            R"("}},{"id":95202,"type":"LogTransform","name":"Log","parameters":{"columns":"id"}},)"
            R"({"id":95203,"type":"RowCountCheck","name":"Count","parameters":{"check_name":"all rows","expected_rows":")" + expected +
            R"("}}],"links":[{"start_node":95201,"end_node":95202},{"start_node":95202,"end_node":95203}]})";
    };
    auto logged = [&](bool disk) {
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(log_graph(disk, "1000")),
              std::string("log + check run (") + (disk ? "disk" : "memory") + "): " + executor.GetLastError());
        const auto facts = executor.GetNodeRunFacts();
        Check(facts.at(95203).outcome == "passed: 1000 rows (expected exactly 1000)",
              "the streamed check counts every row: " + facts.at(95203).outcome);
        auto& registry = cyxwiz::DataRegistry::Instance();
        const auto output = facts.at(95203).output_dataset;
        std::shared_ptr<arrow::Table> table;
        if (auto memory = registry.GetArrowDataset(output)) table = memory->GetArrowTable();
        else if (auto stored = registry.GetParquetBackedDataset(output)) table = stored->ReadAll();
        Check(table && table->num_rows() == 1000, "the check passes every row through");
        std::vector<double> values;
        for (const auto& chunk : table->GetColumnByName("id")->chunks()) {
            const auto floats = std::static_pointer_cast<arrow::FloatArray>(chunk);
            values.insert(values.end(), floats->raw_values(), floats->raw_values() + floats->length());
        }
        for (const auto& name : {facts.at(95202).output_dataset, output, std::string("ds_datainput_95201")})
            registry.UnregisterTabularDataset(name);
        return values;
    };
    // Readers of a table on disk (TOFIX154 step 5): the first rows read only
    // the row groups they need; 0 rows give the columns; a plot's sample is
    // row groups spread over the whole file.
    {
        auto& registry = cyxwiz::DataRegistry::Instance();
        Check(registry.LoadTabularParquet(file.string(), "streaming_preview", true) ==
                  cyxwiz::DataRegistry::TabularLoadBackend::DiskBacked,
              "the fixture opens on disk");
        const auto preview = registry.ReadTablePreview("streaming_preview", 250);
        Check(preview && preview->num_rows() == 250, "a preview reads its first 250 rows");
        const auto columns = registry.ReadTablePreview("streaming_preview", 0);
        Check(columns && columns->num_rows() == 0 && columns->num_columns() == 2, "0 rows give the columns");
        const auto sample = registry.GetParquetBackedDataset("streaming_preview")->ReadSpreadRowGroups(300);
        Check(sample && sample->num_rows() == 300, "a spread sample reads 3 of the 10 row groups");
        auto ids = std::static_pointer_cast<arrow::Int64Array>(
            arrow::Concatenate(sample->GetColumnByName("id")->chunks()).ValueOrDie());
        Check(ids->Value(0) == 0 && ids->Value(299) >= 600, "the sample spans the file, not only its start");
        registry.UnregisterTabularDataset("streaming_preview");
    }

    const auto logged_in_memory = logged(false);
    cyxwiz::SetDataBudgetBytes(1);
    const auto logged_streamed = logged(true);
    {
        cyxwiz::PipelineExecutor failing;
        Check(!failing.ExecutePipeline(log_graph(true, "999")) &&
                  failing.GetLastError().find("expected exactly 999 rows, found 1000") != std::string::npos,
              "a streamed check that fails stops the run: " + failing.GetLastError());
        cyxwiz::DataRegistry::Instance().UnregisterTabularDataset("ds_datainput_95201");
    }
    cyxwiz::SetDataBudgetBytes(0);
    Check(logged_in_memory == logged_streamed, "streamed and in-memory LogTransform agree");
    fs::remove_all(dir);
    std::cout << "Streaming scaler passed\n";
}

void CheckJsonLinesInput() {
    // TOFIX143 P1b: DataInput reads JSON Lines into Arrow (nested objects become
    // structs, arrays lists, keys missing in some rows become nulls).
    namespace fs=std::filesystem;
    const auto dir=fs::temp_directory_path()/"cyxwiz_json_lines_input";
    fs::create_directories(dir);
    const auto jsonl=dir/"records.jsonl", plain=dir/"records.json";
    { std::ofstream file(jsonl,std::ios::binary); file <<
        R"({"id":"r1","split":"train","messages":[{"role":"user","content":"Q1"},{"role":"assistant","content":"A1"}],"evidence":[{"kind":"scripture","reference":"John 3:16"}]})" "\n"
        R"({"id":"r2","split":"validation","messages":[{"role":"user","content":"Q2"},{"role":"assistant","content":"A2"}],"evidence":[{"kind":"teaching","author":"Maclaren"}]})" "\n"; }
    { std::ofstream file(plain,std::ios::binary); file << R"([{"id":"r1"}])"; }
    auto graph=[&](int id,const fs::path& path,const std::string& extra) {
        return R"({"nodes":[{"id":)"+std::to_string(id)+R"(,"type":"DataInput","name":"Records","parameters":{"source_type":"file","type":"json",)"+extra+R"("file_path":")"+
            JsonEscapePath(path.string())+R"("}}],"links":[]})";
    };
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(graph(92001,jsonl,"")),"JSON Lines input: "+executor.GetLastError());
    auto loaded=cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_datainput_92001");
    Check(loaded!=nullptr,"JSON Lines dataset registered");
    const auto table=loaded->GetArrowTable();
    Check(table->num_rows()==2 && table->num_columns()==4,"JSON Lines rows and columns");
    const auto messages=table->GetColumnByName("messages");
    Check(messages && messages->type()->id()==arrow::Type::LIST &&
          std::static_pointer_cast<arrow::ListType>(messages->type())->value_type()->id()==arrow::Type::STRUCT,
          "JSON Lines arrays of objects become list<struct>");
    const auto evidence=std::static_pointer_cast<arrow::ListType>(table->GetColumnByName("evidence")->type());
    const auto fields=std::static_pointer_cast<arrow::StructType>(evidence->value_type());
    Check(fields->GetFieldByName("reference") && fields->GetFieldByName("author"),
          "keys from every row are kept: "+evidence->ToString());
    Check(table->GetColumnByName("split")->GetScalar(1).ValueOrDie()->ToString()=="validation","JSON Lines values");
    cyxwiz::PipelineExecutor plain_executor;
    Check(!plain_executor.ExecutePipeline(graph(92002,plain,"")),"plain JSON must be refused");
    Check(plain_executor.GetLastError().find("JSON Lines")!=std::string::npos,
          "plain JSON error names JSON Lines: "+plain_executor.GetLastError());
    cyxwiz::PipelineExecutor flagged;
    Check(!flagged.ExecutePipeline(graph(92003,plain,R"("json_lines":"true",)")),"a JSON array is not JSON Lines");
    // SQL reads the nested JSON Lines columns (lists of structs) and returns flat columns.
    const std::string sql_graph =
        R"({"nodes":[{"id":92011,"type":"DataInput","name":"Records","parameters":{"source_type":"file","type":"json","json_lines":"true","file_path":")"+
        JsonEscapePath(jsonl.string())+
        R"("}},{"id":92012,"type":"SQLQuery","name":"Answers","parameters":{"sql_contract_version":"1","input_alias":"records","query":"SELECT id, list_filter(messages, m -> m.role = 'assistant')[1].content AS answer, CAST(len(evidence) AS BIGINT) AS n_evidence, evidence[1].kind AS first_kind FROM records ORDER BY id"}}],"links":[{"start_node":92011,"end_node":92012}]})";
    cyxwiz::PipelineExecutor sql_executor;
    Check(sql_executor.ExecutePipeline(sql_graph),"SQL over JSON Lines: "+sql_executor.GetLastError());
    auto answers=cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_sql_92012");
    Check(answers && answers->GetArrowTable()->num_rows()==2,"SQL over JSON Lines rows");
    const auto answer_table=answers->GetArrowTable();
    Check(answer_table->GetColumnByName("answer")->GetScalar(1).ValueOrDie()->ToString()=="A2" &&
          answer_table->GetColumnByName("first_kind")->GetScalar(0).ValueOrDie()->ToString()=="scripture",
          "SQL reads nested list<struct> fields");
    const std::string nested_result =
        R"({"nodes":[{"id":92013,"type":"DataInput","name":"Records","parameters":{"source_type":"file","type":"json","json_lines":"true","file_path":")"+
        JsonEscapePath(jsonl.string())+
        R"("}},{"id":92014,"type":"SQLQuery","name":"Nested out","parameters":{"sql_contract_version":"1","input_alias":"records","query":"SELECT messages FROM records"}}],"links":[{"start_node":92013,"end_node":92014}]})";
    cyxwiz::PipelineExecutor nested_executor;
    Check(!nested_executor.ExecutePipeline(nested_result),"nested SQL results stay refused (results are flat)");
    fs::remove_all(dir);
    std::cout<<"JSON Lines input passed\n";
}

void CheckTokenizerProjectVocabulary() {
    // A saved graph stores the vocabulary project-relative. The executor must
    // resolve it against the project root (like Data Input paths); without a
    // root the missing file is reported as missing, not as "fit on train only".
    namespace fs=std::filesystem;
    const auto project=fs::temp_directory_path()/"cyxwiz_tokenizer_project_vocab";
    fs::remove_all(project); fs::create_directories(project/"vocab");
    const auto train_csv=project/"train.csv", mixed_csv=project/"mixed.csv";
    { std::ofstream file(train_csv); file << "document_id,split,text\nA,train,abcdefg\nB,train,XY\n"; }
    { std::ofstream file(mixed_csv); file << "document_id,split,text\nA,train,abcdefg\nB,validation,XY\nC,test,abc\n"; }
    const auto graph=[](const fs::path& csv, const std::string& vocab, const std::string& build) {
        return R"({"nodes":[{"id":91101,"type":"DataInput","name":"Documents","parameters":{"source_type":"file","type":"csv","has_header":"true","file_path":")"+JsonEscapePath(csv.string())+
            R"("}},{"id":91102,"type":"TextTokenizer","name":"Windows","parameters":{"text_col":"text","document_id_col":"document_id","split_col":"split","output_mode":"causal_windows","tokenizer_type":"3","lowercase":"false","max_length":"3","max_vocab_size":"260","min_word_freq":"1","vocab_build_if_missing":")"+build+
            R"(","vocab_file":")"+JsonEscapePath(vocab)+R"("}}],"links":[{"start_node":91101,"end_node":91102}]})";
    };
    {
        cyxwiz::PipelineExecutor fit;
        Check(fit.ExecutePipeline(graph(train_csv,(project/"vocab"/"tok.vocab").string(),"true")),
              "fit project vocabulary: "+fit.GetLastError());
        Check(fs::exists(project/"vocab"/"tok.vocab"),"vocabulary saved in the project");
    }
    {
        cyxwiz::PipelineExecutor executor; executor.SetProjectRoot(project.string());
        Check(executor.ExecutePipeline(graph(mixed_csv,"vocab/tok.vocab","false")),
              "project-relative vocabulary loads for train, validation and test: "+executor.GetLastError());
        auto produced=cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_operator_TextTokenizer_91102");
        Check(produced && produced->GetArrowTable()->num_rows()>=3,"windows for every split");
    }
    {
        cyxwiz::PipelineExecutor executor;
        Check(!executor.ExecutePipeline(graph(mixed_csv,"vocab/tok.vocab","false")) &&
                  executor.GetLastError().find("does not exist")!=std::string::npos &&
                  executor.GetLastError().find("Fit vocabulary")==std::string::npos,
              "missing vocabulary is named as missing (got: "+executor.GetLastError()+")");
    }
    fs::remove_all(project);
    std::cout<<"Tokenizer project vocabulary passed\n";
}

// TOFIX248: a plain text file runs through Data Input as a Text file, cut
// into document_id, split, text rows the Tokenizer's causal windows read,
// the same table the dialog's reader makes; a .txt resolves to it by name.
void CheckPlainTextDataInput() {
    namespace fs=std::filesystem;
    const auto dir=fs::temp_directory_path()/"cyxwiz_plain_text_input";
    fs::remove_all(dir); fs::create_directories(dir);
    std::string text;
    for (int i=0;i<200;++i) text+="line "+std::to_string(i)+" of the corpus\n";
    const auto bare=dir/"corpus", txt=dir/"corpus.txt";
    { std::ofstream file(bare,std::ios::binary); file<<text; }
    { std::ofstream file(txt,std::ios::binary); file<<text; }
    const auto graph=[](const fs::path& path, const std::string& type, const std::string& split) {
        return R"({"nodes":[{"id":94001,"type":"DataInput","name":"Text","parameters":{"source_type":"file","file_type":")"+type+
            R"(","file_path":")"+JsonEscapePath(path.string())+R"(","text_piece_chars":"300","text_max_chars":"5000","text_split_label":")"+split+
            R"("}},{"id":94002,"type":"TextTokenizer","name":"Windows","parameters":{"text_col":"text","document_id_col":"document_id","split_col":"split","output_mode":"causal_windows","tokenizer_type":"2","lowercase":"false","max_length":"16","max_vocab_size":"64","min_word_freq":"1","vocab_build_if_missing":"false","vocab_file":""}}],"links":[{"start_node":94001,"end_node":94002}]})";
    };
    cyxwiz::PlainTextOptions options;
    options.piece_chars=300; options.max_chars=5000;
    const auto expected=cyxwiz::BuildPlainTextTable(text,options).table;
    for (const auto& [path,type] : std::vector<std::pair<fs::path,std::string>>{{bare,"txt"},{txt,"auto"}}) {
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(graph(path,type,"train")),
              "text file -> Tokenizer causal windows ("+type+"): "+executor.GetLastError());
        auto& registry=cyxwiz::DataRegistry::Instance();
        const auto input=registry.GetArrowDataset("ds_datainput_94001");
        Check(input && input->GetArrowTable()->Equals(*expected),
              "Train's table equals the dialog reader's ("+type+")");
        const auto windows=registry.GetArrowDataset("ds_operator_TextTokenizer_94002");
        Check(windows && windows->GetArrowTable()->num_rows()>0 && windows->GetArrowTable()->GetColumnByName("token_ids"),
              "causal windows from the cut text ("+type+")");
        registry.UnloadDataset("ds_datainput_94001");
        registry.UnloadDataset("ds_operator_TextTokenizer_94002");
    }
    {
        cyxwiz::PipelineExecutor executor;
        Check(!executor.ExecutePipeline(graph(bare,"txt","training")) &&
                  executor.GetLastError().find("text_split_label")!=std::string::npos,
              "a bad split label is named (got: "+executor.GetLastError()+")");
    }
    fs::remove_all(dir);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout<<"Plain text Data Input passed\n";
}

void CheckExportPathBase() {
    // New export nodes resolve a relative path against the project root, like
    // Data Input; nodes without path_base (older graphs) keep the exports folder.
    namespace fs=std::filesystem;
    const auto project=fs::temp_directory_path()/"cyxwiz_export_path_base";
    fs::remove_all(project); fs::create_directories(project);
    const auto csv=project/"in.csv";
    { std::ofstream file(csv); file << "a,b\n1,2\n3,4\n"; }
    const auto run=[&](const std::string& export_params) {
        const std::string graph=
            R"({"nodes":[{"id":93001,"type":"DataInput","name":"In","parameters":{"source_type":"file","type":"csv","has_header":"true","file_path":")"+JsonEscapePath(csv.string())+
            R"("}},{"id":93002,"type":"ExportParquet","name":"Out","parameters":{)"+export_params+
            R"(}}],"links":[{"start_node":93001,"end_node":93002}]})";
        cyxwiz::PipelineExecutor executor;
        executor.SetProjectRoot(project.string());
        executor.SetExportRoot((project/"exports").string());
        Check(executor.ExecutePipeline(graph),"export path base: "+executor.GetLastError());
    };
    run(R"("file_path":"out/project.parquet","path_base":"project")");
    Check(fs::exists(project/"out"/"project.parquet"),"path_base=project writes under the project root");
    run(R"("file_path":"out/legacy.parquet")");
    Check(fs::exists(project/"exports"/"out"/"legacy.parquet"),"no path_base keeps the exports folder (older graphs)");
    run(R"("file_path":"out/explicit.parquet","path_base":"exports")");
    Check(fs::exists(project/"exports"/"out"/"explicit.parquet"),"path_base=exports writes under exports");
    run(R"("file_path":"","path_base":"project")");
    Check(!fs::is_empty(project/"exports"),"an empty path still uses the exports folder");
    fs::remove_all(project);
    std::cout<<"Export path base passed\n";
}

void CheckBooleanFiltering() {
    const auto path = std::filesystem::temp_directory_path() /
        "cyxwiz_filter_boolean_regression.csv";
    {
        std::ofstream file(path);
        file << "id,admitted,split\n1,false,unassigned\n2,true,unassigned\n"
                "3,,unassigned\n4,false,train\n";
    }
    auto run = [&](const std::string& condition, bool valid,
                   const std::vector<int>& expected, const std::string& error) {
        const std::string graph =
            R"({"nodes":[{"id":92001,"type":"DataInput","name":"Input","parameters":{"source_type":"file","type":"csv","file_path":")" +
            JsonEscapePath(path.string()) +
            R"(","has_header":"true"}},{"id":92002,"type":"FilterRows","name":"Filter","parameters":{"condition":")" +
            condition + R"("}}],"links":[{"start_node":92001,"end_node":92002}]})";
        cyxwiz::PipelineExecutor executor;
        const bool success = executor.ExecutePipeline(graph);
        Check(success == valid, condition + ": " + executor.GetLastError());
        if (!valid) {
            Check(executor.GetLastError().find(error) != std::string::npos,
                  "Boolean filter should explain invalid comparison: " + condition);
            return;
        }
        auto output = cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_filter_92002");
        Check(output != nullptr, "Boolean filter output registered");
        auto table = output->GetArrowTable();
        Check(table->schema()->GetFieldByName("admitted")->type()->id() == arrow::Type::BOOL,
              "Boolean field type preserved");
        Check(table->num_rows() == static_cast<int64_t>(expected.size()),
              "Boolean filter row count, including null exclusion: " + condition);
        for (size_t i = 0; i < expected.size(); ++i) {
            Check(ReadNumericValue(table, "id", i) == expected[i],
                  "Boolean filter row membership: " + condition);
        }
    };
    run("admitted = false", true, {1,4}, "");
    run("admitted = TrUe", true, {2}, "");
    run("admitted != false", true, {2}, "");
    run("admitted <> true", true, {1,4}, "");
    run("admitted = false AND split = 'unassigned'", true, {1}, "");
    run("(admitted = false AND split = 'unassigned') OR id = 3", true, {1,3}, "");
    run("admitted = 'false'", false, {}, "requires an unquoted true or false");
    run("admitted = 0", false, {}, "requires an unquoted true or false");
    run("admitted = invalid", false, {}, "requires an unquoted true or false");
    run("admitted > false", false, {}, "only supports equality");
    run("id = true", false, {}, "requires a numeric literal");
    std::filesystem::remove(path);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "Boolean filter regression passed\n";
}

// Integration probe: real selected archive -> DataInput -> ExportParquet -> registry reload.
// Output must be new, so verification cannot replace existing corpus artifacts.
void CheckArchiveTextPipeline(const std::string& path, const std::string& member,
                              const std::string& output_path, bool html = false, int64_t expected_rows = 1) {
    Check(!std::filesystem::exists(output_path), "Archive probe output already exists");
    const auto source = nlohmann::json({{"id",93001},{"type","DataInput"},{"name","ZIP documents"},
        {"parameters",{{"source_type","file"},{"file_type","zip_text"},{"file_path",path},{"archive_member",member}}}}).dump();
    const auto output = R"({"id":93002,"type":"ExportParquet","name":"Save document","parameters":{"file_path":")" +
        JsonEscapePath(output_path) + R"("}})";
    const std::string cleaner = R"HTML({"id":93003,"type":"TextCleanNode","name":"HTML body","parameters":{"text_column":"text","html_mode":"parsed_html","remove_html":"true","lowercase":"false","remove_special_chars":"false","html_begin_comment":"(Begin Body)","html_end_comment":"(End Body)"}})HTML";
    const auto graph = "{\"nodes\":[" + source + "," + (html ? cleaner + "," : "") + output +
        (html ? R"(],"links":[{"start_node":93001,"end_node":93003},{"start_node":93003,"end_node":93002}]})"
              : R"(],"links":[{"start_node":93001,"end_node":93002}]})");
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(graph), "ZIP pipeline failed: " + executor.GetLastError());
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto loaded = registry.GetArrowDataset(html ? "ds_textclean_93003" : "ds_datainput_93001");
    const auto reloaded = registry.LoadParquetToArrow(output_path, "archive_probe_reload");
    Check(loaded && reloaded, "Document tables registered");
    const auto table = loaded->GetArrowTable();
    Check(table->num_rows() == expected_rows && table->num_columns() == (html ? 9 : 6) && table->ValidateFull().ok(), "Document table contract");
    Check(table->Equals(*reloaded->GetArrowTable(), false), "Parquet preserves all document fields");
    if (html) {
        const auto raw = registry.GetArrowDataset("ds_datainput_93001")->GetArrowTable();
        for (int i=0;i<raw->num_columns();++i) Check(raw->column(i)->Equals(table->column(i)), "HTML preserves source and provenance");
        const auto clean = table->GetColumnByName("text_cleaned")->GetScalar(0).ValueOrDie()->ToString();
        if (expected_rows == 1) Check(clean.find("The Creation.") != std::string::npos && clean.find("Table of Contents") == std::string::npos,
            "HTML retains commentary heading, excludes navigation");
    }
    std::cout << "Archive DataInput/export/reload passed: " << output_path << "\n";
    registry.UnloadDataset("ds_datainput_93001");
    registry.UnloadDataset("archive_probe_reload");
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
}

// TOFIX101 package B: a relative Data Input path resolves against the project
// root, so saved graphs stop pinning absolute developer paths.
void CheckProjectRelativeDataInput() {
    namespace fs = std::filesystem;
    Check(cyxwiz::ResolveProjectDataPath("datasets/a.csv", "") == "datasets/a.csv",
          "no project root keeps the relative path unchanged");
    const fs::path root = fs::temp_directory_path() / "cyxwiz_project_relative_input";
    Check(cyxwiz::ResolveProjectDataPath("datasets/raw/../a.csv", root.string()) ==
              (root / "datasets" / "a.csv").lexically_normal().string(),
          "relative path joins the project root, normalized");
    const std::string absolute = (fs::temp_directory_path() / "elsewhere.csv").string();
    Check(cyxwiz::ResolveProjectDataPath(absolute, root.string()) == absolute,
          "absolute path is used as written");
    Check(cyxwiz::ResolveProjectDataPath("", root.string()).empty(), "empty stays empty");
    fs::create_directories(root / "datasets" / "raw");
    Check(cyxwiz::MakeProjectRelativePath((root / "datasets" / "raw" / "web.zip").string(),
                                          root.string()) == "datasets/raw/web.zip",
          "a picked file inside the project is stored project-relative");
    Check(cyxwiz::MakeProjectRelativePath(absolute, root.string()) == absolute,
          "a picked file outside the project keeps its absolute path");
    Check(cyxwiz::MakeProjectRelativePath("datasets/a.csv", root.string()) == "datasets/a.csv",
          "an already relative path is unchanged");
    Check(cyxwiz::ResolveProjectDataPath(
              cyxwiz::MakeProjectRelativePath((root / "datasets" / "raw" / "web.zip").string(),
                                              root.string()), root.string()) ==
              (root / "datasets" / "raw" / "web.zip").lexically_normal().string(),
          "store-then-resolve round-trips to the same file");

    // A repo-relative example path that is not under the project (or with no
    // project) resolves by walking up from the open graph's folder.
    const fs::path repo = fs::temp_directory_path() / "cyxwiz_graph_relative_repo";
    fs::create_directories(repo / "examples" / "ner" / "generated");
    { std::ofstream(repo / "examples" / "ner" / "generated" / "s.csv") << "a\n1\n"; }
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile((repo / "examples" / "ner" / "g.cyxgraph").string());
    const std::string expected =
        (repo / "examples" / "ner" / "generated" / "s.csv").lexically_normal().string();
    Check(cyxwiz::ResolveProjectDataPath("examples/ner/generated/s.csv", "") == expected,
          "with no project, a repo-relative path is found above the graph's folder");
    Check(cyxwiz::ResolveProjectDataPath("examples/ner/generated/s.csv", root.string()) == expected,
          "a path missing under the project also falls back to the graph's folders");
    Check(cyxwiz::ResolveProjectDataPath("examples/ner/generated/missing.csv", "") ==
              "examples/ner/generated/missing.csv",
          "a path found nowhere keeps the project rule's result");
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile("");
    Check(cyxwiz::ResolveProjectDataPath("examples/ner/generated/s.csv", "") ==
              "examples/ner/generated/s.csv",
          "with no graph open the fallback is off");
    fs::remove_all(repo);

    fs::create_directories(root / "datasets");
    {
        std::ofstream file(root / "datasets" / "verses.csv");
        file << "id,text\n1,In the beginning\n2,And the earth\n3,\n";
    }
    const std::string graph =
        R"({"nodes":[{"id":92101,"type":"DataInput","name":"Relative input","parameters":{"source_type":"file","type":"csv","file_path":"datasets/verses.csv","has_header":"true"}}],"links":[]})";
    {
        // Without a project root the relative path is looked up in the working
        // directory, where it does not exist: fails, as before.
        cyxwiz::PipelineExecutor legacy;
        Check(!legacy.ExecutePipeline(graph),
              "relative source without a project root is not silently found");
    }
    cyxwiz::PipelineExecutor executor;
    executor.SetProjectRoot(root.string());
    Check(executor.ExecutePipeline(graph),
          "relative source resolves against the project root: " + executor.GetLastError());
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto loaded = registry.GetArrowDataset("ds_datainput_92101");
    Check(loaded && loaded->GetArrowTable()->num_rows() == 3,
          "project-relative CSV loads all three rows");
    registry.UnregisterTabularDataset("ds_datainput_92101");
    fs::remove_all(root);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "Project-relative Data Input passed\n";
}

// TOFIX101 package B: a Preparation Recipe runs as its steps, through the same
// executor and operators as the equivalent plain graph.
// TOFIX101 package C: the SQL step (contract 1) runs a read-only SELECT over a
// named input inside the pipeline, in a restricted DuckDB connection.
void CheckSqlStep() {
    namespace fs = std::filesystem;
    using json = nlohmann::json;
    const fs::path parquet_path = fs::temp_directory_path() / "cyxwiz_sql_step_document.parquet";
    {
        // One document row with verse lines, like the WEB archive member.
        arrow::StringBuilder ids, texts;
        Check(ids.Append("web").ok() &&
                  texts.Append("GEN 1:1 In the beginning\nGEN 1:2 \nGEN 1:3 And God said\n"
                               "not a verse line\n").ok(),
              "build document columns");
        std::shared_ptr<arrow::Array> id_array, text_array;
        Check(ids.Finish(&id_array).ok() && texts.Finish(&text_array).ok(), "finish document columns");
        auto table = arrow::Table::Make(
            arrow::schema({arrow::field("document_id", arrow::utf8()), arrow::field("text", arrow::utf8())}),
            {id_array, text_array});
        auto sink = arrow::io::FileOutputStream::Open(parquet_path.string());
        Check(sink.ok(), "open parquet sink");
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *sink, 64).ok(),
              "write document parquet");
        Check((*sink)->Close().ok(), "close parquet sink");
    }
    const std::string parse_verses =
        "WITH lines AS ("
        " SELECT document_id, unnest(string_split(text, chr(10))) AS raw_line,"
        " generate_subscripts(string_split(text, chr(10)), 1) AS source_line FROM document"
        "), verses AS ("
        " SELECT *, regexp_extract(raw_line, '^([A-Z0-9]{3}) ([0-9]+):([0-9]+)( (.*))?$', 1) AS book_code,"
        " CAST(regexp_extract(raw_line, '^([A-Z0-9]{3}) ([0-9]+):([0-9]+)( (.*))?$', 2) AS BIGINT) AS chapter,"
        " CAST(regexp_extract(raw_line, '^([A-Z0-9]{3}) ([0-9]+):([0-9]+)( (.*))?$', 3) AS BIGINT) AS verse,"
        " regexp_extract(raw_line, '^([A-Z0-9]{3}) ([0-9]+):([0-9]+)( (.*))?$', 5) AS source_text"
        " FROM lines WHERE regexp_full_match(raw_line, '[A-Z0-9]{3} [0-9]+:[0-9]+( .*)?')"
        ") SELECT book_code, chapter, verse, trim(source_text) AS text,"
        " length(trim(source_text)) = 0 AS empty_text, CAST(source_line AS BIGINT) AS source_line"
        " FROM verses ORDER BY source_line";

    const json input = {{"id", 1}, {"type", "DataInput"}, {"name", "WEB document"},
        {"parameters", {{"source_type", "file"}, {"type", "parquet"}, {"file_path", parquet_path.string()}}}};
    const auto sql_node = [](int id, const std::string& query, const std::string& alias, bool versioned) {
        json params = {{"query", query}, {"input_alias", alias}};
        if (versioned) params["sql_contract_version"] = "1";
        return json{{"id", id}, {"type", "SQLQuery"}, {"name", "Parse verses"}, {"parameters", params}};
    };
    const auto graph = [&](const json& step) {
        return json{{"nodes", json::array({input, step})},
                    {"links", json::array({{{"start_node", 1}, {"end_node", step.at("id")}}})}}.dump();
    };
    auto& registry = cyxwiz::DataRegistry::Instance();

    {
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(graph(sql_node(2, parse_verses, "document", true))),
              "SQL step parses the verse lines: " + executor.GetLastError());
        const auto result = registry.GetArrowDataset("ds_sql_2");
        Check(result != nullptr, "SQL step registers its result");
        const auto table = result->GetArrowTable();
        Check(table->num_rows() == 3, "3 verse lines, the non-verse line excluded");
        Check(table->schema()->GetFieldIndex("empty_text") >= 0 &&
                  table->schema()->GetFieldByName("chapter")->type()->id() == arrow::Type::INT64 &&
                  table->schema()->GetFieldByName("empty_text")->type()->id() == arrow::Type::BOOL,
              "typed result columns survive the round trip");
        const auto empty = std::static_pointer_cast<arrow::BooleanArray>(
            table->GetColumnByName("empty_text")->chunk(0));
        const auto verse = std::static_pointer_cast<arrow::Int64Array>(
            table->GetColumnByName("verse")->chunk(0));
        Check(verse->Value(0) == 1 && verse->Value(1) == 2 && verse->Value(2) == 3,
              "verses come back in source order");
        Check(!empty->Value(0) && empty->Value(1) && !empty->Value(2),
              "the empty verse is kept as a record, flagged empty");
        registry.UnregisterTabularDataset("ds_sql_2");
    }

    // Inside a Preparation Recipe: SQL parse, then a filter step.
    {
        using gui::NodeType;
        const auto T = [](NodeType type) { return static_cast<int>(type); };
        json source = input;
        source["type"] = T(NodeType::DataInput);
        json sql = sql_node(2, parse_verses, "document", true);
        sql["type"] = T(NodeType::SQLQuery);
        const json keep = {{"id", 3}, {"type", T(NodeType::FilterRows)}, {"name", "Keep nonempty"},
            {"parameters", {{"condition", "empty_text = false"}}}};
        const json wrapper = {{"id", 5}, {"type", T(NodeType::Subgraph)}, {"name", "web_prepare"},
            {"parameters", {{cyxwiz::kRecipeRoleParameter, cyxwiz::kPreparationRecipeRole},
                            {cyxwiz::kRecipeContractParameter, cyxwiz::kPreparationRecipeContractVersion}}}};
        const auto link = [](int id, int from, int to) {
            return json{{"id", id}, {"from_node", from}, {"to_node", to}, {"from_pin_index", 0}, {"to_pin_index", 0}};
        };
        const json document = {{"nodes", json::array({source, wrapper})}, {"links", json::array({link(10, 1, 5)})},
            {"subgraph_contract_version", 1},
            {"subgraphs", json::array({{{"node_id", 5}, {"expanded", false}, {"nodes", json::array({sql, keep})},
                {"links", json::array({link(11, 2, 3)})},
                {"inputs", json::array({{{"node_id", 2}, {"pin_index", 0}}})},
                {"outputs", json::array({{{"node_id", 3}, {"pin_index", 0}}})}}})}};
        const json lowered = cyxwiz::LowerPreparationRecipes(document);
        json pipeline{{"nodes", json::array()}, {"links", json::array()}};
        for (const auto& n : lowered.at("nodes")) {
            const char* name = cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
                static_cast<NodeType>(n.at("type").get<int>()));
            Check(name != nullptr, "runtime name for recipe node");
            pipeline["nodes"].push_back({{"id", n.at("id")}, {"type", name}, {"name", n.at("name")},
                                         {"parameters", n.at("parameters")}});
        }
        for (const auto& l : lowered.at("links"))
            pipeline["links"].push_back({{"start_node", l.at("from_node")}, {"end_node", l.at("to_node")},
                                         {"start_pin_index", l.at("from_pin_index")},
                                         {"end_pin_index", l.at("to_pin_index")}});
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(pipeline.dump()),
              "recipe with a SQL step runs: " + executor.GetLastError());
        const auto result = registry.GetArrowDataset("ds_filter_3");
        Check(result && result->GetArrowTable()->num_rows() == 2,
              "recipe: SQL parse then filter keeps the 2 nonempty verses");
        registry.UnregisterTabularDataset("ds_filter_3");
        registry.UnregisterTabularDataset("ds_sql_2");
    }

    const auto rejects = [&](const json& step, const std::string& needle, const std::string& what) {
        cyxwiz::PipelineExecutor executor;
        const bool ran = executor.ExecutePipeline(graph(step));
        Check(!ran && executor.GetLastError().find(needle) != std::string::npos,
              what + " (got: " + executor.GetLastError() + ")");
    };
    rejects(sql_node(2, "SELECT * FROM document", "document", false), "sql_contract_version",
            "an unversioned (older source-shaped) SQL node is not executed");
    rejects(sql_node(2, "SELECT 1 AS a; SELECT 2 AS b", "document", true), "exactly one statement",
            "two statements are rejected");
    rejects(sql_node(2, "CREATE TABLE copy AS SELECT * FROM document", "document", true),
            "read-only SELECT", "a non-SELECT statement is rejected");
    rejects(sql_node(2, "SELECT * FROM read_csv('" + parquet_path.generic_string() + "')", "document", true),
            "disabled", "file access from SQL is refused by DuckDB itself");
    rejects(sql_node(2, "SELECT [1, 2] AS numbers FROM document", "document", true),
            "cannot be returned exactly", "a list result column fails closed instead of turning into text");
    rejects(sql_node(2, "SELECT * FROM document", "1doc", true), "must start with a letter",
            "an invalid input alias is rejected");
    rejects(sql_node(2, "SELECT * FROM missing_table", "document", true), "missing_table",
            "an unknown table is reported by name");
    rejects(sql_node(2, "SELECT verse_number FROM document", "document", true), "verse_number",
            "a column the input does not have is reported by name before running (bad schema)");

    // Cancellation reaches DuckDB: a long query stops soon after RequestCancel.
    {
        cyxwiz::PipelineExecutor executor;
        std::atomic<bool> saw_error{false};
        executor.SetNodeExecutionCallback([&](int id, cyxwiz::PipelineNodeExecutionEvent event, const std::string&) {
            if (id == 2 && event == cyxwiz::PipelineNodeExecutionEvent::Error) saw_error = true;
        });
        std::thread canceller([&executor] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            executor.RequestCancel();
        });
        const auto start = std::chrono::steady_clock::now();
        const bool ran = executor.ExecutePipeline(graph(sql_node(2,
            "SELECT count(*) AS n FROM range(20000000000) AS r(x), document", "document", true)));
        const auto elapsed = std::chrono::steady_clock::now() - start;
        canceller.join();
        Check(!ran && executor.IsCancelled(), "a cancelled SQL step does not report success");
        Check(!saw_error && !executor.GetNodeRunFacts().count(2),
              "a cancelled SQL step does not publish a failure badge or a result");
        Check(elapsed < std::chrono::seconds(20), "cancellation stops the query promptly");
    }

    fs::remove(parquet_path);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "SQL step (contract 1) passed\n";
}

// TOFIX101 package E: the Check step passes data through when the
// count holds and stops the run when it does not.
void CheckRowCountCheckStep() {
    namespace fs = std::filesystem;
    using json = nlohmann::json;
    const fs::path csv = fs::temp_directory_path() / "cyxwiz_row_count_check.csv";
    {
        std::ofstream file(csv);
        file << "id,text,empty_text\n1,In the beginning,false\n2,,true\n3,And God said,false\n"
                "4,,true\n5,Let there be light,false\n";
    }
    const json input = {{"id", 1}, {"type", "DataInput"}, {"name", "Verses"},
        {"parameters", {{"source_type", "file"}, {"type", "csv"}, {"file_path", csv.string()},
                        {"has_header", "true"}}}};
    const auto check = [](int id, json params) {
        return json{{"id", id}, {"type", "RowCountCheck"}, {"name", "Check"}, {"parameters", params}};
    };
    const auto run = [&](const json& step, std::string& error) {
        const json graph = {{"nodes", json::array({input, step})},
                            {"links", json::array({{{"start_node", 1}, {"end_node", step.at("id")}}})}};
        cyxwiz::PipelineExecutor executor;
        const bool ok = executor.ExecutePipeline(graph.dump());
        error = executor.GetLastError();
        return ok;
    };
    auto& registry = cyxwiz::DataRegistry::Instance();
    std::string error;

    Check(run(check(2, {{"check_name", "all verses"}, {"expected_rows", "5"}}), error),
          "exact row count passes: " + error);
    const auto passed = registry.GetArrowDataset("ds_operator_RowCountCheck_2");
    const auto source = registry.GetArrowDataset("ds_datainput_1");
    Check(passed && source && passed->GetArrowTable()->Equals(*source->GetArrowTable(), true),
          "a passing check hands the same table downstream");
    Check(run(check(2, {{"check_name", "empty verses"}, {"expected_rows", "2"},
                        {"count_true_column", "empty_text"}}), error),
          "counting rows where a boolean column is true passes: " + error);
    Check(run(check(2, {{"min_rows", "3"}, {"max_rows", "5"}}), error), "a range check passes: " + error);

    Check(!run(check(2, {{"check_name", "all verses"}, {"expected_rows", "6"}}), error) &&
              error.find("'all verses' failed: expected exactly 6 rows, found 5") != std::string::npos,
          "a wrong count stops the run with the numbers (got: " + error + ")");
    Check(!registry.GetArrowDataset("ds_operator_RowCountCheck_2"),
          "a failed check leaves no result from its earlier, passing run");
    {
        // Two checks in a row: when the first fails, the second (never
        // reached) keeps no result from the earlier run either.
        const auto chain = [&](const std::string& first_expected) {
            const json graph = {{"nodes", json::array({input, check(2, {{"expected_rows", first_expected}}), check(3, {{"expected_rows", "5"}})})},
                                {"links", json::array({{{"start_node", 1}, {"end_node", 2}}, {{"start_node", 2}, {"end_node", 3}}})}};
            cyxwiz::PipelineExecutor executor;
            return executor.ExecutePipeline(graph.dump());
        };
        Check(chain("5") && registry.GetArrowDataset("ds_operator_RowCountCheck_3"), "both checks pass and the second has a result");
        Check(!chain("6") && !registry.GetArrowDataset("ds_operator_RowCountCheck_3"),
              "a check after a failed one keeps no result from the earlier run");
    }
    Check(!run(check(2, {{"expected_rows", "3"}, {"count_true_column", "empty_text"}}), error) &&
              error.find("rows where empty_text is true, found 2") != std::string::npos,
          "a wrong conditional count names the column (got: " + error + ")");
    Check(!run(check(2, {{"max_rows", "4"}}), error) && error.find("at most 4") != std::string::npos,
          "an upper bound is enforced (got: " + error + ")");
    Check(!run(check(2, {{"expected_rows", "5"}, {"count_true_column", "text"}}), error) &&
              error.find("must be boolean") != std::string::npos,
          "a non-boolean count column is rejected (got: " + error + ")");
    Check(!run(check(2, {{"expected_rows", "5"}, {"count_true_column", "missing"}}), error) &&
              error.find("'missing' not found") != std::string::npos,
          "a missing count column is rejected (got: " + error + ")");
    Check(!run(check(2, {{"check_name", "nothing set"}}), error) &&
              error.find("expected_rows") != std::string::npos,
          "a check without an expectation is a configuration error (got: " + error + ")");
    Check(!run(check(2, {{"expected_rows", "five"}}), error) &&
              error.find("whole number") != std::string::npos,
          "a non-numeric expectation is rejected (got: " + error + ")");
    Check(!run(check(2, {{"expected_rows", "5"}, {"on_failure", "quarantine"}}), error),
          "policies other than stop are not accepted yet");
    Check(run(check(2, {{"expected_rows", "3"}, {"count_column", "empty_text"},
                        {"count_value", "false"}}), error),
          "counting rows where a column equals a value passes: " + error);
    Check(run(check(2, {{"expected_rows", "1"}, {"count_column", "text"},
                        {"count_value", "And God said"}}), error),
          "text values compare exactly: " + error);
    Check(!run(check(2, {{"expected_rows", "2"}, {"count_column", "id"}, {"count_value", "3"}}), error) &&
              error.find("rows where id = '3', found 1") != std::string::npos,
          "a wrong value count stops the run and names column and value (got: " + error + ")");
    Check(!run(check(2, {{"expected_rows", "1"}, {"count_column", "id"}}), error) &&
              error.find("needs a count_value") != std::string::npos,
          "count_column without count_value is a configuration error (got: " + error + ")");
    Check(!run(check(2, {{"expected_rows", "1"}, {"count_column", "id"}, {"count_value", "1"},
                         {"count_true_column", "empty_text"}}), error) &&
              error.find("not both") != std::string::npos,
          "the two count modes are exclusive (got: " + error + ")");

    // TOFIX148 D4: the other kinds of the one check model.
    Check(run(check(2, {{"check", "allowed_values"}, {"column", "empty_text"}, {"allowed", "true, false"}}), error),
          "allowed values pass: " + error);
    Check(!run(check(2, {{"check", "allowed_values"}, {"check_name", "flags"}, {"column", "empty_text"}, {"allowed", "false"}}), error) &&
              error.find("'flags' failed: empty_text has 2 value(s) outside false (first: 'true')") != std::string::npos,
          "a value outside the list stops the run with the count and the first value (got: " + error + ")");
    Check(run(check(2, {{"check", "unique"}, {"columns", "id"}}), error), "unique ids pass: " + error);
    Check(run(check(2, {{"check", "unique"}, {"columns", "empty_text, id"}}), error), "unique column pairs pass: " + error);
    Check(!run(check(2, {{"check", "unique"}, {"columns", "empty_text"}}), error) &&
              error.find("empty_text repeats in 3 row(s) (first: 'false')") != std::string::npos,
          "a repeated value stops the run (got: " + error + ")");
    Check(run(check(2, {{"check", "not_empty"}, {"column", "id"}}), error), "a filled column passes: " + error);
    Check(!run(check(2, {{"check", "not_empty"}, {"column", "text"}}), error) &&
              error.find("text is empty in 2 row(s)") != std::string::npos,
          "empty text stops the run (got: " + error + ")");
    Check(run(check(2, {{"check", "range"}, {"column", "id"}, {"min_value", "1"}, {"max_value", "5"}}), error),
          "values in range pass: " + error);
    Check(!run(check(2, {{"check", "range"}, {"column", "id"}, {"max_value", "4.5"}}), error) &&
              error.find("id is not at most 4.5 in 1 row(s) (first: 5)") != std::string::npos,
          "a value out of range stops the run (got: " + error + ")");
    Check(!run(check(2, {{"check", "range"}, {"column", "text"}, {"min_value", "0"}}), error) &&
              error.find("needs a numeric column") != std::string::npos,
          "a range check on text is rejected (got: " + error + ")");
    Check(!run(check(2, {{"check", "allowed_values"}, {"column", "text"}}), error) &&
              error.find("list the allowed values") != std::string::npos,
          "allowed values need a list (got: " + error + ")");
    Check(!run(check(2, {{"check", "between"}, {"column", "id"}}), error) && error.find("is not one of") != std::string::npos,
          "an unknown kind is a configuration error (got: " + error + ")");

    registry.UnregisterTabularDataset("ds_operator_RowCountCheck_2");
    fs::remove(csv);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "Check step passed\n";
}

// TOFIX101 package C2: a SQL step reads several named inputs (one pin each),
// and a Preparation Recipe (contract 2) can take several dataset inputs.
void CheckSqlNamedInputs() {
    namespace fs = std::filesystem;
    using json = nlohmann::json;
    const fs::path chapters_csv = fs::temp_directory_path() / "cyxwiz_c2_chapters.csv";
    const fs::path manifest_csv = fs::temp_directory_path() / "cyxwiz_c2_manifest.csv";
    {
        std::ofstream chapters(chapters_csv);
        chapters << "document_id,book_code,chapter,text\nGEN.1,GEN,1,In the beginning\n"
                    "GEN.2,GEN,2,Thus the heavens\nEXO.1,EXO,1,These are the names\nEXO.2,EXO,2,And there went\n";
        std::ofstream manifest(manifest_csv);
        manifest << "partition_document_id,split\nGEN.1,train\nGEN.2,validation\nEXO.1,train\nEXO.2,test\n";
    }
    const auto source = [](int id, const fs::path& path, const std::string& name) {
        return json{{"id", id}, {"type", "DataInput"}, {"name", name},
                    {"parameters", {{"source_type", "file"}, {"type", "csv"},
                                    {"file_path", path.string()}, {"has_header", "true"}}}};
    };
    const std::string join_sql =
        "SELECT c.document_id, c.book_code, c.chapter, m.split FROM chapters c "
        "JOIN manifest m ON c.document_id = m.partition_document_id ORDER BY c.book_code, c.chapter";
    const auto sql = [&](const std::string& aliases) {
        return json{{"id", 3}, {"type", "SQLQuery"}, {"name", "Attach split"},
                    {"parameters", {{"query", join_sql}, {"input_aliases", aliases},
                                    {"sql_contract_version", "1"}}}};
    };
    const auto pin_link = [](int from, int to, int pin) {
        return json{{"start_node", from}, {"end_node", to}, {"start_pin_index", 0}, {"end_pin_index", pin}};
    };
    auto& registry = cyxwiz::DataRegistry::Instance();

    {
        const json graph = {{"nodes", json::array({source(1, chapters_csv, "Chapters"),
                                                   source(2, manifest_csv, "Manifest"),
                                                   sql("chapters, manifest")})},
                            {"links", json::array({pin_link(1, 3, 0), pin_link(2, 3, 1)})}};
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(graph.dump()), "two named inputs join: " + executor.GetLastError());
        const auto result = registry.GetArrowDataset("ds_sql_3");
        Check(result && result->GetArrowTable()->num_rows() == 4, "join keeps all four chapters");
        const auto split = std::static_pointer_cast<arrow::StringArray>(
            result->GetArrowTable()->GetColumnByName("split")->chunk(0));
        Check(split->GetString(0) == "train" && split->GetString(1) == "test" &&
                  split->GetString(2) == "train" && split->GetString(3) == "validation",
              "each chapter gets its own split, ordered by book and chapter");
        registry.UnregisterTabularDataset("ds_sql_3");
    }
    {
        // Pin order decides which table is which: swapping the links swaps the
        // names, so the join finds no manifest columns on 'manifest'.
        const json graph = {{"nodes", json::array({source(1, chapters_csv, "Chapters"),
                                                   source(2, manifest_csv, "Manifest"),
                                                   sql("chapters, manifest")})},
                            {"links", json::array({pin_link(1, 3, 1), pin_link(2, 3, 0)})}};
        cyxwiz::PipelineExecutor executor;
        Check(!executor.ExecutePipeline(graph.dump()) &&
                  executor.GetLastError().find("partition_document_id") != std::string::npos,
              "inputs bind by pin, not by link order (got: " + executor.GetLastError() + ")");
    }
    {
        const json graph = {{"nodes", json::array({source(1, chapters_csv, "Chapters"),
                                                   sql("chapters, manifest")})},
                            {"links", json::array({pin_link(1, 3, 0)})}};
        cyxwiz::PipelineExecutor executor;
        Check(!executor.ExecutePipeline(graph.dump()) &&
                  executor.GetLastError().find("requires exactly 2 input connections") != std::string::npos,
              "two names need two connections (got: " + executor.GetLastError() + ")");
    }
    Check(cyxwiz::SqlStepInputAliases({{"input_aliases", " chapters , manifest ,"}}) ==
              std::vector<std::string>({"chapters", "manifest"}),
          "alias list is trimmed and blank entries dropped");
    Check(cyxwiz::SqlStepInputAliases({{"input_alias", "document"}}) == std::vector<std::string>({"document"}),
          "single alias still works");
    Check(cyxwiz::SqlStepInputAliases({}) == std::vector<std::string>({"input"}), "default alias");

    // Recipe contract 2: two dataset inputs into one recipe holding the SQL step.
    {
        using gui::NodeType;
        const auto T = [](NodeType type) { return static_cast<int>(type); };
        json chapters = source(1, chapters_csv, "Chapters");
        chapters["type"] = T(NodeType::DataInput);
        json manifest = source(2, manifest_csv, "Manifest");
        manifest["type"] = T(NodeType::DataInput);
        json step = sql("chapters, manifest");
        step["type"] = T(NodeType::SQLQuery);
        const auto doc_link = [](int id, int from, int to, int to_pin) {
            return json{{"id", id}, {"from_node", from}, {"to_node", to},
                        {"from_pin_index", 0}, {"to_pin_index", to_pin}};
        };
        const auto recipe = [&](const std::string& contract) {
            json wrapper = {{"id", 5}, {"type", T(NodeType::Subgraph)}, {"name", "attach_split"},
                {"parameters", {{cyxwiz::kRecipeRoleParameter, cyxwiz::kPreparationRecipeRole},
                                {cyxwiz::kRecipeContractParameter, contract}}}};
            return json{{"nodes", json::array({chapters, manifest, wrapper})},
                        {"links", json::array({doc_link(10, 1, 5, 0), doc_link(11, 2, 5, 1)})},
                        {"subgraph_contract_version", 1},
                        {"subgraphs", json::array({{{"node_id", 5}, {"expanded", false},
                            {"nodes", json::array({step})}, {"links", json::array()},
                            {"inputs", json::array({{{"node_id", 3}, {"pin_index", 0}},
                                                    {{"node_id", 3}, {"pin_index", 1}}})},
                            {"outputs", json::array({{{"node_id", 3}, {"pin_index", 0}}})}}})}};
        };
        const json lowered = cyxwiz::LowerPreparationRecipes(recipe("2"));
        bool pin0 = false, pin1 = false;
        for (const auto& l : lowered.at("links")) {
            pin0 |= l.at("from_node") == 1 && l.at("to_node") == 3 && l.at("to_pin_index") == 0;
            pin1 |= l.at("from_node") == 2 && l.at("to_node") == 3 && l.at("to_pin_index") == 1;
        }
        Check(pin0 && pin1, "recipe input i is rewired to the step's pin i");
        json pipeline{{"nodes", json::array()}, {"links", json::array()}};
        for (const auto& n : lowered.at("nodes"))
            pipeline["nodes"].push_back({{"id", n.at("id")},
                {"type", cyxwiz::ResolvePipelineRuntimeLegacyTypeName(static_cast<NodeType>(n.at("type").get<int>()))},
                {"name", n.at("name")}, {"parameters", n.at("parameters")}});
        for (const auto& l : lowered.at("links"))
            pipeline["links"].push_back({{"start_node", l.at("from_node")}, {"end_node", l.at("to_node")},
                {"start_pin_index", l.at("from_pin_index")}, {"end_pin_index", l.at("to_pin_index")}});
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(pipeline.dump()), "contract 2 recipe with two inputs runs: " + executor.GetLastError());
        const auto result = registry.GetArrowDataset("ds_sql_3");
        Check(result && result->GetArrowTable()->num_rows() == 4, "recipe join result has four rows");
        registry.UnregisterTabularDataset("ds_sql_3");

        std::string error;
        try { (void)cyxwiz::LowerPreparationRecipes(recipe("1")); } catch (const std::exception& e) { error = e.what(); }
        Check(error.find("exactly one dataset input") != std::string::npos,
              "a contract 1 recipe still takes exactly one input (got: " + error + ")");
    }

    fs::remove(chapters_csv);
    fs::remove(manifest_csv);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "SQL named inputs and recipe contract 2 passed\n";
}

void CheckPreparationRecipe() {
    namespace fs = std::filesystem;
    using gui::NodeType;
    using json = nlohmann::json;
    const auto T = [](NodeType type) { return static_cast<int>(type); };
    const auto Name = [](int type) {
        const char* name = cyxwiz::ResolvePipelineRuntimeLegacyTypeName(static_cast<NodeType>(type));
        Check(name != nullptr, "runtime name for node type " + std::to_string(type));
        return std::string(name);
    };
    const fs::path csv = fs::temp_directory_path() / "cyxwiz_recipe_verses.csv";
    {
        std::ofstream file(csv);
        file << "id,book,text,empty_text\n1,GEN,In the beginning,false\n2,GEN,,true\n"
                "3,EXO,These are the names,false\n4,GEN,And the earth,false\n";
    }
    const json input = {{"id", 1}, {"type", T(NodeType::DataInput)}, {"name", "Verses"},
        {"parameters", {{"source_type", "file"}, {"type", "csv"}, {"file_path", csv.string()},
                        {"has_header", "true"}}}};
    const json filter = {{"id", 2}, {"type", T(NodeType::FilterRows)}, {"name", "Keep nonempty"},
        {"parameters", {{"condition", "empty_text = false"}}}};
    const json select = {{"id", 3}, {"type", T(NodeType::SelectColumns)}, {"name", "Keep text"},
        {"parameters", {{"columns", "id,book,text"}}}};
    const auto link = [](int id, int from, int to) {
        return json{{"id", id}, {"from_node", from}, {"to_node", to},
                    {"from_pin_index", 0}, {"to_pin_index", 0}};
    };
    const json recipe_wrapper = {{"id", 5}, {"type", T(NodeType::Subgraph)}, {"name", "web_review"},
        {"parameters", {{cyxwiz::kRecipeRoleParameter, cyxwiz::kPreparationRecipeRole},
                        {cyxwiz::kRecipeContractParameter, cyxwiz::kPreparationRecipeContractVersion}}}};
    const auto Document = [&](const json& wrapper, const json& steps, const json& internal,
                              const json& inputs, const json& outputs) {
        return json{{"nodes", json::array({input, wrapper})},
                    {"links", json::array({link(10, 1, 5)})},
                    {"subgraph_contract_version", 1},
                    {"subgraphs", json::array({{{"node_id", 5}, {"expanded", false},
                        {"nodes", steps}, {"links", internal},
                        {"inputs", inputs}, {"outputs", outputs}}})}};
    };
    const json in_bind = json::array({{{"node_id", 2}, {"pin_index", 0}}});
    const json out_bind = json::array({{{"node_id", 3}, {"pin_index", 0}}});
    const json doc = Document(recipe_wrapper, json::array({filter, select}),
                              json::array({link(11, 2, 3)}), in_bind, out_bind);

    const json lowered = cyxwiz::LowerPreparationRecipes(doc);
    Check(lowered.at("nodes").size() == 3, "lowering keeps the source and both steps, drops the wrapper");
    Check(lowered.at("links").size() == 2, "lowering rewires the wrapper link and keeps the internal link");
    Check(lowered.at("recipe_steps").at("2") == 5 && lowered.at("recipe_steps").at("3") == 5,
          "each step is attributed to its recipe");
    bool rewired = false;
    for (const auto& l : lowered.at("links"))
        rewired |= l.at("from_node") == 1 && l.at("to_node") == 2;
    Check(rewired, "the source now feeds the first recipe step");

    const auto ToPipeline = [&](const json& nodes, const json& links) {
        json p{{"nodes", json::array()}, {"links", json::array()}};
        for (const auto& n : nodes)
            p["nodes"].push_back({{"id", n.at("id")}, {"type", Name(n.at("type").get<int>())},
                                  {"name", n.at("name")}, {"parameters", n.at("parameters")}});
        for (const auto& l : links)
            p["links"].push_back({{"start_node", l.at("from_node")}, {"end_node", l.at("to_node")},
                                  {"start_pin_index", l.at("from_pin_index")},
                                  {"end_pin_index", l.at("to_pin_index")}});
        return p.dump();
    };
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto RunAndTake = [&](const std::string& pipeline, const std::string& dataset) {
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(pipeline), "pipeline run: " + executor.GetLastError());
        const auto result = registry.GetArrowDataset(dataset);
        Check(result != nullptr, "result dataset " + dataset);
        return result->GetArrowTable();
    };
    const auto via_recipe = RunAndTake(ToPipeline(lowered.at("nodes"), lowered.at("links")),
                                       "ds_select_3");
    const auto via_nodes = RunAndTake(
        ToPipeline(json::array({input, filter, select}), json::array({link(10, 1, 2), link(11, 2, 3)})),
        "ds_select_3");
    Check(via_recipe->num_rows() == 3 && via_recipe->num_columns() == 3,
          "recipe keeps the 3 nonempty rows and the 3 selected columns");
    Check(via_recipe->Equals(*via_nodes, true), "recipe output equals the plain-node graph output");

    const auto Rejects = [&](const json& document, const std::string& needle, const std::string& what) {
        std::string error;
        try { (void)cyxwiz::LowerPreparationRecipes(document); } catch (const std::exception& e) { error = e.what(); }
        Check(error.find(needle) != std::string::npos, what + " (got: " + error + ")");
    };
    json duplicate = doc;
    duplicate["subgraphs"][0]["links"].push_back(link(12, 2, 3));
    Rejects(duplicate, "multiple connections", "two links cannot satisfy one input");
    json missing = doc;
    missing["subgraphs"][0]["inputs"][0]["node_id"] = 999;
    Rejects(missing, "missing step", "input binding names an existing step");
    json loop = doc;
    loop["subgraphs"][0]["nodes"][0]["type"] = T(NodeType::JoinTables);
    auto back = link(12, 3, 2);
    back["to_pin_index"] = 1;
    loop["subgraphs"][0]["links"].push_back(back);
    Rejects(loop, "cycle", "a cyclic path into the recipe output is rejected");
    json visual = recipe_wrapper;
    visual["parameters"] = json::object();
    Rejects(Document(visual, json::array({filter, select}), json::array({link(11, 2, 3)}), in_bind, out_bind),
            "visual group", "a plain visual group is never silently executable");
    json future = recipe_wrapper;
    future["parameters"][cyxwiz::kRecipeContractParameter] = "3";
    Rejects(Document(future, json::array({filter, select}), json::array({link(11, 2, 3)}), in_bind, out_bind),
            "contract version", "an unknown recipe contract version is rejected");
    json contract_one = recipe_wrapper;
    contract_one["parameters"][cyxwiz::kRecipeContractParameter] = "1";
    Rejects(Document(contract_one, json::array({filter, select}), json::array({link(11, 2, 3)}),
                     json::array({in_bind.at(0), {{"node_id", 3}, {"pin_index", 0}}}), out_bind),
            "exactly one dataset input", "contract 1 takes one input");
    json inner_source = input;
    inner_source["id"] = 6;
    Rejects(Document(recipe_wrapper, json::array({filter, inner_source}), json::array(), in_bind,
                     json::array({{{"node_id", 2}, {"pin_index", 0}}})),
            "pipeline stages", "a source inside a recipe is rejected");
    json dangling = select;
    dangling["id"] = 7;
    Rejects(Document(recipe_wrapper, json::array({filter, select, dangling}),
                     json::array({link(11, 2, 3), link(12, 2, 7)}), in_bind, out_bind),
            "does not lead to the recipe output", "a dangling step is rejected");
    const json join = {{"id", 8}, {"type", T(NodeType::JoinTables)}, {"name", "Join"},
        {"parameters", {{"left_on", "id"}, {"right_on", "id"}, {"join_type", "inner"}}}};
    Rejects(Document(recipe_wrapper, json::array({filter, join}), json::array({link(13, 2, 8)}), in_bind,
                     json::array({{{"node_id", 8}, {"pin_index", 0}}})),
            "needs 2", "a join with only one bound input is rejected");

    registry.UnregisterTabularDataset("ds_select_3");
    fs::remove(csv);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "Preparation Recipe lowering passed\n";
}

// TOFIX140: the analysis demo graph (examples/cyxgraph/analysis) opens as saved
// and each Plot node's lane runs, as a double-click does in the Engine: Log
// Transform -> Robust Scaler -> PCA -> K-Means / DBSCAN on the selected device.
void CheckCustomerSegmentsDemoGraph() {
    namespace fs = std::filesystem;
    using gui::NodeType;
    const fs::path graph_path = fs::path(CYXWIZ_SOURCE_ROOT) / "examples" / "cyxgraph" / "analysis" /
                                "customer_segments_analysis.cyxgraph";
    std::ifstream in(graph_path, std::ios::binary);
    Check(static_cast<bool>(in), "demo graph: cannot open " + graph_path.string());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    cyxwiz::GraphDocument graph;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(text, graph, error), "demo graph: loads: " + error);
    Check(graph.links.size() == 8, "demo graph: all 8 links resolve");
    const auto type_of = [&](int id) {
        for (const auto& node : graph.nodes) if (node.id == id) return node.type;
        return NodeType::Dense;
    };
    Check(type_of(1) == NodeType::DataInput && type_of(2) == NodeType::LogTransform &&
              type_of(3) == NodeType::RobustScaler && type_of(4) == NodeType::PCANode &&
              type_of(5) == NodeType::KMeansCluster && type_of(6) == NodeType::DBSCANCluster &&
              type_of(7) == NodeType::Plot && type_of(8) == NodeType::Plot && type_of(9) == NodeType::Plot,
          "demo graph: node types");
    // The CSV path is relative: found beside the graph, as when the Engine opens it.
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile(graph_path.string());

    const auto run_plot = [&](int plot_id) {
        const auto plan = cyxwiz::plot::PlanNodeResult(plot_id, graph.nodes, graph.links,
                                                       [](const std::string&) { return false; });
        Check(plan.state == cyxwiz::plot::NodeResultPlan::State::Run,
              "demo graph: plot " + std::to_string(plot_id) + " is runnable: " + plan.reason);
        cyxwiz::PipelineExecutor executor;
        Check(executor.ExecutePipeline(plan.pipeline_json),
              "demo graph: plot " + std::to_string(plot_id) + " runs: " + executor.GetLastError());
        const auto it = executor.NodeResults().find(plan.feeder_id);
        Check(it != executor.NodeResults().end(), "demo graph: feeder result named");
        auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(it->second);
        Check(dataset != nullptr, "demo graph: feeder table registered");
        return dataset->GetArrowTable();
    };
    const auto int_column = [](const std::shared_ptr<arrow::Table>& table, const std::string& name) {
        const auto column = table->GetColumnByName(name);
        Check(column != nullptr, "demo graph: column " + name);
        std::vector<int> values;
        for (const auto& chunk : column->chunks()) {
            const auto& ints = static_cast<const arrow::Int32Array&>(*chunk);
            for (int64_t i = 0; i < ints.length(); ++i) values.push_back(ints.Value(i));
        }
        return values;
    };

    // PCA: two components plus the segment codes, every row kept.
    const auto pca = run_plot(7);
    Check(pca->num_rows() == 248 && pca->GetColumnByName("pc_0") && pca->GetColumnByName("pc_1"),
          "demo graph: PCA gives pc_0, pc_1 for 248 rows");
    // The label passes through PCA as it is (TOFIX223 0.7): the segment names.
    const auto segment_column = pca->GetColumnByName("y");
    Check(segment_column && segment_column->type()->id() == arrow::Type::STRING,
          "demo graph: PCA keeps the text segment label as text");
    std::map<std::string, int> segment_sizes;
    for (const auto& chunk : segment_column->chunks()) {
        const auto& names = static_cast<const arrow::StringArray&>(*chunk);
        for (int64_t i = 0; i < names.length(); ++i) ++segment_sizes[names.GetString(i)];
    }
    std::string outlier_name;
    for (const auto& [name, size] : segment_sizes) if (size == 8) outlier_name = name;
    Check(segment_sizes.size() == 5 && !outlier_name.empty(), "demo graph: 4 segments of 60 and 8 outliers");
    std::vector<std::string> segment;
    for (const auto& chunk : segment_column->chunks()) {
        const auto& names = static_cast<const arrow::StringArray&>(*chunk);
        for (int64_t i = 0; i < names.length(); ++i) segment.push_back(names.GetString(i));
    }

    // K-Means: each cluster is (almost) one segment.
    const std::vector<int> kmeans = int_column(run_plot(8), "cluster_id");
    std::map<int, std::map<std::string, int>> counts;
    for (size_t i = 0; i < kmeans.size(); ++i) if (segment[i] != outlier_name) ++counts[kmeans[i]][segment[i]];
    int agree = 0;
    for (const auto& [cluster, by_segment] : counts) {
        int best = 0;
        for (const auto& entry : by_segment) best = std::max(best, entry.second);
        agree += best;
    }
    Check(counts.size() == 4 && agree >= 228, "demo graph: K-Means recovers the segments (" +
                                                   std::to_string(agree) + " of 240)");

    // DBSCAN: four clusters, and most planted outliers are noise.
    const std::vector<int> dbscan = int_column(run_plot(9), "cluster_id");
    std::set<int> clusters;
    int noise_outliers = 0;
    for (size_t i = 0; i < dbscan.size(); ++i) {
        if (dbscan[i] >= 0) clusters.insert(dbscan[i]);
        if (dbscan[i] == -1 && segment[i] == outlier_name) ++noise_outliers;
    }
    Check(clusters.size() == 4 && noise_outliers >= 5, "demo graph: DBSCAN finds 4 clusters and flags " +
                                                           std::to_string(noise_outliers) + " of 8 outliers");
    std::cout << "demo graph: customer segments analysis runs (K-Means " << agree << "/240, DBSCAN noise outliers "
              << noise_outliers << "/8)\n";
}

void CheckDataInputFormats() {
    namespace fs = std::filesystem;
    using nlohmann::json;
    const auto pipeline = [](const std::map<std::string, std::string>& parameters) {
        return json{{"nodes", json::array({{
            {"id", 9904}, {"type", "DataInput"}, {"name", "FormatTest"},
            {"parameters", parameters}}})}, {"links", json::array()}};
    };
    const auto csv_path = fs::temp_directory_path() /
        ("cyxwiz_data_input_formats_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".csv");
    {
        std::ofstream csv(csv_path);
        csv << "x,label\n1,a\n2,b\n3,c\n";
    }
    auto& registry = cyxwiz::DataRegistry::Instance();
    for (bool default_header : {true, false}) {
        std::map<std::string, std::string> parameters{
            {"source_type", "file"}, {"file_path", csv_path.string()}, {"file_type", "auto"}};
        if (!default_header) parameters["has_header"] = "false";
        cyxwiz::PipelineExecutor executor;
        const bool executed = executor.ExecutePipeline(pipeline(parameters).dump());
        Check(executed, "Auto CSV should execute: " + executor.GetLastError());
        auto dataset = registry.GetArrowDataset("ds_datainput_9904");
        Check(dataset != nullptr, "Auto CSV must register its table");
        Check(dataset->GetNumRows() == (default_header ? 3 : 4),
              "Auto CSV must preserve its header default and honor explicit false");
        Check(dataset->GetSchema()->field(0)->name() == (default_header ? "x" : "f0"),
              "Auto CSV must preserve column names when no header setting is saved");
        registry.UnregisterTabularDataset("ds_datainput_9904");
    }
    fs::remove(csv_path);
    for (const auto* key : {"type", "file_type"}) {
        for (const auto* format : {"auto", "hdf5"}) {
            for (const auto* extension : {"h5", "HDF5", "hdf"}) {
                cyxwiz::PipelineExecutor executor;
                Check(!executor.ExecutePipeline(pipeline({
                    {"source_type", "file"}, {key, format},
                    {"file_path", std::string("not-opened.") + extension}}).dump()),
                    "Explicit and Auto HDF5 of a missing file must fail");
                const auto error = executor.GetLastError();
                // With HighFive the HDF5 reader runs and names the source it
                // could not open; without it the format is refused up front.
                const bool reason = cyxwiz::data_input::kHdf5BuildAvailable
                    ? error.find("DataInput HDF5") != std::string::npos
                    : error.find("not supported") != std::string::npos;
                Check(reason && (error.find("HDF5") != std::string::npos || error.find("hdf5") != std::string::npos),
                      "HDF5 must fail with an HDF5 reason: " + error);
            }
        }
    }
    std::cout << "Data Input formats passed (2 CSV configurations, 12 HDF5 failures)\n";
}

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--data-input-formats")) {
        CheckDataInputFormats();
        if (argc == 2) return 0;
    }
    if (argc == 6 && std::string(argv[1]) == "--html-selection") {
        std::ifstream file(argv[3], std::ios::binary);
        Check(file.good(), "Cannot open member selection file");
        const std::string selection((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        CheckArchiveTextPipeline(argv[2], selection, argv[4], true, std::stoll(argv[5])); return 0;
    }

    if (argc == 5 && std::string(argv[1]) == "--html-text") {
        CheckArchiveTextPipeline(argv[2],argv[3],argv[4],true); return 0;
    }
    // Runs one pipeline JSON file (runtime node names) as the product would,
    // for real-data probes such as the Berean WEB SQL step. Exit 0 on success.
    // Runs a saved graph document (numeric node types, optional recipes) the
    // way the node editor does: lower Preparation Recipes, map runtime names,
    // execute. Headless rehearsal of a saved graph in a fresh process.
    if (argc == 3 && std::string(argv[1]) == "--run-graph-document") {
        std::ifstream file(argv[2], std::ios::binary);
        Check(file.good(), std::string("Cannot open graph document ") + argv[2]);
        const auto document = nlohmann::json::parse(file);
        nlohmann::json lowered;
        try {
            lowered = cyxwiz::LowerPreparationRecipes(document);
        } catch (const std::exception& e) {
            std::cout << "PIPELINE FAILED: " << e.what() << std::endl;
            return 1;
        }
        nlohmann::json pipeline{{"nodes", nlohmann::json::array()}, {"links", nlohmann::json::array()}};
        for (const auto& n : lowered.at("nodes")) {
            const char* name = cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
                static_cast<gui::NodeType>(n.at("type").get<int>()));
            Check(name != nullptr, "no runtime name for node type " + std::to_string(n.at("type").get<int>()));
            pipeline["nodes"].push_back({{"id", n.at("id")}, {"type", name}, {"name", n.at("name")},
                                         {"parameters", n.at("parameters")}});
        }
        for (const auto& l : lowered.at("links"))
            pipeline["links"].push_back({{"start_node", l.at("from_node")}, {"end_node", l.at("to_node")},
                                         {"start_pin_index", l.value("from_pin_index", 0)},
                                         {"end_pin_index", l.value("to_pin_index", 0)}});
        cyxwiz::PipelineExecutor executor;
        const bool ok = executor.ExecutePipeline(pipeline.dump());
        std::cout << (ok ? std::string("PIPELINE OK") : "PIPELINE FAILED: " + executor.GetLastError())
                  << std::endl;
        cyxwiz::AsyncTaskManager::Instance().Shutdown();
        return ok ? 0 : 1;
    }
    if (argc == 3 && std::string(argv[1]) == "--run-pipeline") {
        std::ifstream file(argv[2], std::ios::binary);
        Check(file.good(), std::string("Cannot open pipeline file ") + argv[2]);
        const std::string pipeline((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        cyxwiz::PipelineExecutor executor;
        const bool ok = executor.ExecutePipeline(pipeline);
        std::cout << (ok ? std::string("PIPELINE OK") : "PIPELINE FAILED: " + executor.GetLastError())
                  << std::endl;
        cyxwiz::AsyncTaskManager::Instance().Shutdown();
        return ok ? 0 : 1;
    }
    if (argc == 5 && std::string(argv[1]) == "--archive-text") {
        CheckArchiveTextPipeline(argv[2], argv[3], argv[4]); return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--boolean-filter") { CheckBooleanFiltering(); return 0; }
    if (argc == 2 && std::string(argv[1]) == "--ordered-text-aggregation") {
        CheckOrderedTextAggregation();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--project-relative-input") {
        CheckProjectRelativeDataInput();
        return 0;
    }
    if (argc == 1) CheckOrderedTextAggregation();
    if (argc == 1) CheckProjectRelativeDataInput();
    if (argc == 2 && std::string(argv[1]) == "--preparation-recipe") {
        CheckPreparationRecipe();
        return 0;
    }
    if (argc == 1) CheckPreparationRecipe();
    if (argc == 2 && std::string(argv[1]) == "--sql-step") {
        CheckSqlStep();
        return 0;
    }
    if (argc == 1) CheckSqlStep();
    if (argc == 2 && std::string(argv[1]) == "--row-count-check") {
        CheckRowCountCheckStep();
        return 0;
    }
    if (argc == 1) CheckRowCountCheckStep();
    if (argc == 2 && std::string(argv[1]) == "--sql-named-inputs") {
        CheckSqlNamedInputs();
        return 0;
    }
    if (argc == 1) CheckSqlNamedInputs();
    if(argc==2 && std::string(argv[1])=="--document-token-windows") { CheckDocumentWindowPipeline(); return 0; }
    if(argc==2 && std::string(argv[1])=="--tokenizer-project-vocab") { CheckTokenizerProjectVocabulary(); return 0; }
    if(argc==2 && std::string(argv[1])=="--export-path-base") { CheckExportPathBase(); return 0; }
    if(argc==2 && std::string(argv[1])=="--json-lines") { CheckJsonLinesInput(); return 0; }
    if(argc==1) CheckJsonLinesInput();
    if(argc==2 && std::string(argv[1])=="--node-run-facts") { CheckNodeRunFacts(); return 0; }
    if(argc==2 && std::string(argv[1])=="--lazy") { CheckLazyEvaluation(); return 0; }
    if(argc==2 && std::string(argv[1])=="--streaming") { CheckStreamingScaler(); CheckUniqueOnDisk(); return 0; }
    if(argc==1) { CheckStreamingScaler(); CheckUniqueOnDisk(); }
    if(argc==1) CheckLazyEvaluation();
    if(argc==2 && std::string(argv[1])=="--siblings") { CheckSiblingBranchesRunAtOnce(); return 0; }
    if(argc==1) CheckSiblingBranchesRunAtOnce();
    if(argc==2 && std::string(argv[1])=="--sql-parts") { CheckSqlPartQueries(); return 0; }
    if(argc==2 && std::string(argv[1])=="--guided") { CheckGuidedOperations(); return 0; }
    if(argc==1) { CheckNodeRunFacts(); CheckSqlPartQueries(); CheckGuidedOperations(); }
    if(argc==1) CheckExportPathBase();
    if(argc==1) CheckTokenizerProjectVocabulary();
    if(argc==2 && std::string(argv[1])=="--plain-text") { CheckPlainTextDataInput(); return 0; }
    if(argc==1) CheckPlainTextDataInput();
    if (argc == 2 &&
        std::string(argv[1]) == "--async-task-terminal-contract") {
        CheckAsyncTaskTerminalContract();
        return 0;
    }
    if (argc == 2 &&
        std::string(argv[1]) == "--export-parquet-path-only") {
        CheckFocusedExportParquetPathOnly();
        cyxwiz::AsyncTaskManager::Instance().Shutdown();
        return 0;
    }
    if (argc == 2 &&
        std::string(argv[1]) == "--export-output-paths") {
        CheckFocusedExportOutputPaths();
        return 0;
    }
    if (argc == 2 &&
        std::string(argv[1]) == "--track70-ingestion-limits") {
        CheckAsyncTaskProgressContract();
        CheckTrack70RowAndColumnLimits();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--plot-lane") {
        CheckPlotLaneRunsOnlyTheClosure();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--analysis-demo") {
        CheckCustomerSegmentsDemoGraph();
        return 0;
    }
    if (argc == 2 &&
        std::string(argv[1]) == "--pipeline-ingestion-cache") {
        CheckPipelineDataInputUsesProjectIngestionCache();
        return 0;
    }

    namespace fs = std::filesystem;
    CheckAsyncTaskProgressContract();
    CheckValidationBadSchemaRoutingCoverage();
    CheckTrack70RowAndColumnLimits();
    CheckPipelineDataInputUsesProjectIngestionCache();
    CheckDataInputQuoteCharacter();
    CheckPlotLaneRunsOnlyTheClosure();
    CheckCustomerSegmentsDemoGraph();

    auto& registry = cyxwiz::DataRegistry::Instance();

    registry.UnloadDataset("ds_datainput_1");
    registry.UnloadDataset("ds_datainput_222");
    registry.UnloadDataset("ds_datainput_429");
    registry.UnloadDataset("ds_datainput_432");
    registry.UnloadDataset("ds_datainput_9901");
    registry.UnloadDataset("ds_operator_StandardScaler_2");
    registry.UnloadDataset("ds_operator_ACFNode_202");
    registry.UnloadDataset("ds_operator_DecisionTreeClassifier_211");
    registry.UnloadDataset("ds_operator_RandomForestClassifier_213");
    registry.UnloadDataset("ds_operator_GradientBoostingClassifier_219");
    registry.UnloadDataset("ds_operator_TreeModelPredictor_223");
    registry.UnloadDataset("ds_operator_StandardScaler_5004");
    registry.UnloadDataset("ds_operator_StandardScaler_6002");

    const std::string preflight_invalid_schema_json =
        R"({"nodes":[)"
        R"({"id":9901,"type":"DataInput","name":"PreflightInput","parameters":{)"
        R"("source_type":"file","file_path":"ignored.csv","type":"csv"}},)"
        R"({"id":9902,"type":"ACFNode","name":"PreflightBadACF","parameters":{}})"
        R"(],"links":[{"start_node":9901,"end_node":9902}]})";

    cyxwiz::PipelineExecutor preflight_invalid_schema_executor;
    Check(!preflight_invalid_schema_executor.ExecutePipeline(
              preflight_invalid_schema_json),
          "invalid schema should fail before any node execution");
    Check(preflight_invalid_schema_executor.GetLastError().find(
              "missing required parameter 'signal_col'") != std::string::npos,
          "preflight schema validation should report the invalid downstream node: " +
              preflight_invalid_schema_executor.GetLastError());
    Check(registry.GetArrowDataset("ds_datainput_9901") == nullptr,
          "invalid schema must fail before DataInput loads or SQL/operator "
          "execution begins");

    const fs::path csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_operator_routing.csv";
    const fs::path decision_tree_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_decision_tree.csv";
    const fs::path decision_tree_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_decision_tree_model.json";
    const fs::path random_forest_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_random_forest_model.json";
    const fs::path gradient_boosting_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_gradient_boosting_model.json";
    const fs::path naive_bayes_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_naive_bayes_model.json";
    const fs::path knn_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_knn_model.json";
    const fs::path logistic_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_logistic_model.json";
    const fs::path svm_model_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_svm_model.json";
    const fs::path ts_analysis_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_ts_analysis.csv";
    const fs::path export_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_operator_export.csv";
    const fs::path export_csv_alias_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_operator_export_alias.csv";
    const fs::path export_json_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_operator_export.json";
    const fs::path export_parquet_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_operator_export.parquet";
    const fs::path export_parquet_dir =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_operator_export_dir";
    const fs::path default_export_root =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_default_exports";
    const fs::path export_csv_default_path =
        default_export_root / "ds_datainput_573.csv";
    const fs::path data_output_default_csv_path =
        default_export_root / "ds_datainput_31.csv";
    const fs::path data_output_mixed_case_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_data_output_mixed_case.csv";
    const fs::path data_output_path_alias_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_data_output_path_alias.csv";
    const fs::path data_output_file_type_parquet_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_data_output_file_type.parquet";
    const fs::path data_convert_parquet_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_data_convert.parquet";
    const fs::path data_convert_export_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_data_convert_export.csv";
    const fs::path data_convert_from_dataset_parquet_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_data_convert_from_dataset.parquet";
    const fs::path save_dataset_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_save_dataset.csv";
    const fs::path save_dataset_file_type_parquet_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_save_dataset_file_type.parquet";
    const fs::path missing_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_missing_values.csv";
    const fs::path missing_token_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_missing_tokens.csv";
    const fs::path string_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_strings.csv";
    const fs::path mixed_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_mixed.csv";
    const fs::path missing_string_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_missing_strings.csv";
    const fs::path preprocessing_train_csv_path =
        fs::temp_directory_path() / "cyxwiz_preprocessing_state_train.csv";
    const fs::path preprocessing_test_csv_path =
        fs::temp_directory_path() / "cyxwiz_preprocessing_state_test.csv";
    const fs::path scaler_train_csv_path =
        fs::temp_directory_path() / "cyxwiz_scaler_state_train.csv";
    const fs::path scaler_test_csv_path =
        fs::temp_directory_path() / "cyxwiz_scaler_state_test.csv";
    const fs::path fill_state_path =
        fs::temp_directory_path() / "cyxwiz_fill_missing_state.cyxstate.json";
    const fs::path scaler_state_path =
        fs::temp_directory_path() / "cyxwiz_standard_scaler_state.cyxstate.json";
    const fs::path automatic_state_root =
        fs::temp_directory_path() /
        "cyxwiz_automatic_preprocessing_artifacts";
    const fs::path regression_artifact_root =
        fs::temp_directory_path() /
        "cyxwiz_automatic_regression_artifacts";
    const fs::path duplicates_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_duplicates.csv";
    const fs::path json_payload_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_json_payload.csv";
    const fs::path roc_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_roc.csv";
    const fs::path class_metrics_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_class_metrics.csv";
    fs::remove(decision_tree_csv_path);
    fs::remove(decision_tree_model_path);
    fs::remove(random_forest_model_path);
    fs::remove(gradient_boosting_model_path);
    fs::remove(ts_analysis_csv_path);
    fs::remove(export_csv_path);
    fs::remove(export_csv_alias_path);
    fs::remove_all(default_export_root);
    fs::remove_all(export_parquet_dir);
    fs::remove(data_output_mixed_case_csv_path);
    fs::remove(data_output_path_alias_csv_path);
    fs::remove(data_output_file_type_parquet_path);
    fs::remove(data_convert_parquet_path);
    fs::remove(data_convert_parquet_path.string() + ".manifest.json");
    fs::remove(data_convert_export_csv_path);
    fs::remove(data_convert_from_dataset_parquet_path);
    fs::remove(data_convert_from_dataset_parquet_path.string() + ".manifest.json");
    fs::remove(save_dataset_csv_path);
    fs::remove(save_dataset_file_type_parquet_path);
    fs::remove(missing_csv_path);
    fs::remove(missing_token_csv_path);
    fs::remove(string_csv_path);
    fs::remove(mixed_csv_path);
    fs::remove(missing_string_csv_path);
    fs::remove(preprocessing_train_csv_path);
    fs::remove(preprocessing_test_csv_path);
    fs::remove(scaler_train_csv_path);
    fs::remove(scaler_test_csv_path);
    fs::remove(fill_state_path);
    fs::remove(scaler_state_path);
    fs::remove_all(automatic_state_root);
    fs::remove_all(regression_artifact_root);
    fs::remove(duplicates_csv_path);
    fs::remove(json_payload_csv_path);
    fs::remove(roc_csv_path);
    fs::remove(class_metrics_csv_path);
    {
        std::ofstream csv(csv_path);
        csv << "x,y\n";
        csv << "1,10\n";
        csv << "2,20\n";
        csv << "3,30\n";
    }
    {
        std::ofstream csv(json_payload_csv_path);
        csv << "payload\n";
        csv << "\"{\"\"user\"\":{\"\"name\"\":\"\"Ada\"\",\"\"langs\"\":[\"\"C\"\",\"\"Lisp\"\"]}}\"\n";
        csv << "\"{\"\"user\"\":{\"\"name\"\":\"\"Grace\"\",\"\"langs\"\":[\"\"COBOL\"\"]}}\"\n";
    }
    {
        std::ofstream csv(decision_tree_csv_path);
        csv << "x,z,label\n";
        csv << "0.0,4.0,0\n";
        csv << "0.1,3.0,0\n";
        csv << "0.9,2.0,1\n";
        csv << "1.0,1.0,1\n";
    }
    {
        std::ofstream csv(roc_csv_path);
        csv << "actual,score\n";
        csv << "0,0.10\n";
        csv << "1,0.40\n";
        csv << "0,0.35\n";
        csv << "1,0.80\n";
    }
    {
        std::ofstream csv(class_metrics_csv_path);
        csv << "actual,predicted,perfect,nullable\n";
        csv << "cat,cat,cat,\n";
        csv << "cat,dog,cat,\n";
        csv << "dog,dog,dog,\n";
        csv << "bird,cat,bird,\n";
    }
    {
        std::ofstream csv(missing_csv_path);
        csv << "x,y\n";
        csv << "1,10\n";
        csv << ",20\n";
        csv << "3,\n";
    }
    {
        std::ofstream csv(missing_token_csv_path);
        csv << "sensor_a,sensor_b,class\n";
        csv << "1,10,neg\n";
        csv << "na,20,pos\n";
        csv << "3,?,neg\n";
    }
    {
        std::ofstream csv(string_csv_path);
        csv << "phrase\n";
        csv << "tea cup\n";
        csv << "tea mug\n";
    }
    {
        std::ofstream csv(mixed_csv_path);
        csv << "x,y,phrase\n";
        csv << "1,10,tea cup\n";
        csv << "2,20,blue mug\n";
        csv << "3,30,green pot\n";
    }
    {
        std::ofstream csv(missing_string_csv_path);
        csv << "phrase,marker\n";
        csv << "tea cup,a\n";
        csv << ",b\n";
        csv << "blue mug,c\n";
    }
    {
        std::ofstream csv(preprocessing_train_csv_path);
        csv << "x,y,label\n";
        csv << "1,10,neg\n";
        csv << ",20,pos\n";
        csv << "5,30,neg\n";
    }
    {
        std::ofstream csv(preprocessing_test_csv_path);
        csv << "x,y,label\n";
        csv << ",100,neg\n";
        csv << "999,200,pos\n";
    }
    {
        std::ofstream csv(scaler_train_csv_path);
        csv << "x,label\n";
        csv << "1,neg\n";
        csv << "3,pos\n";
        csv << "5,neg\n";
    }
    {
        std::ofstream csv(scaler_test_csv_path);
        csv << "x,label\n";
        csv << "3,neg\n";
        csv << "1003,pos\n";
    }
    {
        std::ofstream csv(duplicates_csv_path);
        csv << "x,y\n";
        csv << "1,10\n";
        csv << "1,11\n";
        csv << "2,20\n";
    }
    {
        std::ofstream csv(ts_analysis_csv_path);
        csv << "signal\n";
        for (int i = 0; i < 32; ++i) {
            csv << (10 + i + (i % 4)) << "\n";
        }
    }

    const std::string projected_data_input_json =
        R"({"nodes":[)"
        R"({"id":9903,"type":"DataInput","name":"ProjectedInput","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true","selected_columns":"[\"x\"]"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor projected_data_input_executor;
    Check(projected_data_input_executor.ExecutePipeline(projected_data_input_json),
          "DataInput selected_columns projection should execute: " +
              projected_data_input_executor.GetLastError());
    auto projected_data_input = registry.GetArrowDataset("ds_datainput_9903");
    Check(projected_data_input != nullptr,
          "projected DataInput dataset should be registered");
    Check(projected_data_input->GetNumColumns() == 1 &&
              projected_data_input->GetSchema()->field(0)->name() == "x",
          "PipelineExecutor DataInput must honor the canonical selected_columns projection");

    const std::string identity_pipeline_json =
        R"({"nodes":[)"
        R"({"id":9910,"type":"DataInput","name":"IdentityInput","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9911,"type":"Identity","name":"Identity","parameters":{}})"
        R"(],"links":[{"start_node":9910,"end_node":9911}]})";

    cyxwiz::PipelineExecutor identity_executor;
    Check(identity_executor.ExecutePipeline(identity_pipeline_json),
          "PipelineExecutor should route Identity through PipelineOperatorFactory: " +
              identity_executor.GetLastError());
    auto identity_input = registry.GetArrowDataset("ds_datainput_9910");
    auto identity_output = registry.GetArrowDataset("ds_operator_Identity_9911");
    Check(identity_input != nullptr && identity_output != nullptr,
          "Identity input and output datasets should remain registered");
    Check(identity_input->GetArrowTable() == identity_output->GetArrowTable(),
          "Identity should preserve the exact Arrow table without copying");

    const std::string pipeline_json =
        R"({"nodes":[)"
        R"({"id":1,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":2,"type":"StandardScaler","name":"Scale","parameters":{)"
        R"("columns":"x","with_mean":"true","with_std":"true"}})"
        R"(],"links":[{"start_node":1,"end_node":2}]})";

    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(pipeline_json),
          "PipelineExecutor routes StandardScaler through PipelineOperatorFactory: " +
              executor.GetLastError());

    auto output = registry.GetArrowDataset("ds_operator_StandardScaler_2");
    Check(output != nullptr, "operator output dataset is registered");

    auto table = output->GetArrowTable();
    Check(table != nullptr, "operator output table exists");
    Check(table->num_rows() == 3, "operator output preserves row count");
    Check(std::fabs(ReadFirstFloatValue(table, "x") - 1.0) > 0.1,
          "operator output changed the scaled column");

    const std::string missing_token_pipeline_json =
        R"({"nodes":[)"
        R"({"id":5001,"type":"DataInput","name":"MissingTokenInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(missing_token_csv_path.string()) +
        R"(","type":"csv","has_header":"true","missing_value_tokens":"na,?"}},)"
        R"({"id":5002,"type":"FillMissing","name":"Fill","parameters":{)"
        R"("strategy":"constant","value":"0"}},)"
        R"({"id":5003,"type":"LabelEncoder","name":"Encode","parameters":{)"
        R"("column":"class"}},)"
        R"({"id":5004,"type":"StandardScaler","name":"ScaleAll","parameters":{)"
        R"("columns":"","label_col":"class","with_mean":"true","with_std":"true"}})"
        R"(],"links":[{"start_node":5001,"end_node":5002},)"
        R"({"start_node":5002,"end_node":5003},)"
        R"({"start_node":5003,"end_node":5004}]})";

    cyxwiz::PipelineExecutor missing_token_executor;
    Check(missing_token_executor.ExecutePipeline(missing_token_pipeline_json),
          "configured missing tokens should remain numeric through preprocessing: " +
              missing_token_executor.GetLastError());
    auto missing_token_output =
        registry.GetArrowDataset("ds_operator_StandardScaler_5004");
    Check(missing_token_output != nullptr,
          "missing-token preprocessing output should be registered");
    auto missing_token_table = missing_token_output->GetArrowTable();
    Check(missing_token_table->schema()->GetFieldByName("sensor_a")->type()->id() ==
              arrow::Type::FLOAT &&
              missing_token_table->schema()->GetFieldByName("sensor_b")->type()->id() ==
              arrow::Type::FLOAT,
          "automatic StandardScaler should transform both numeric sensor columns");
    Check(missing_token_table->schema()->GetFieldByName("class")->type()->id() ==
              arrow::Type::INT32,
          "LabelEncoder should preserve an integer class column excluded from scaling");
    Check(missing_token_table->column(
              missing_token_table->schema()->GetFieldIndex("sensor_a"))->null_count() == 0 &&
              missing_token_table->column(
              missing_token_table->schema()->GetFieldIndex("sensor_b"))->null_count() == 0,
          "FillMissing should replace configured CSV null tokens before scaling");

    const std::string async_pipeline_json =
        R"({"nodes":[)"
        R"({"id":6001,"type":"DataInput","name":"AsyncInput","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":6002,"type":"StandardScaler","name":"AsyncScale","parameters":{)"
        R"("columns":"x","with_mean":"true","with_std":"true"}})"
        R"(],"links":[{"start_node":6001,"end_node":6002}]})";
    const auto async_submission = cyxwiz::SubmitPipelineExecutionTask(
        "Pipeline task regression", async_pipeline_json);
    Check(async_submission.task_id != 0,
          "pipeline execution should return a Tasks-panel task id");
    auto async_task = cyxwiz::AsyncTaskManager::Instance().GetTask(
        async_submission.task_id);
    Check(async_task != nullptr,
          "submitted pipeline should be observable through AsyncTaskManager");
    for (int i = 0; i < 1000; ++i) {
        async_task = cyxwiz::AsyncTaskManager::Instance().GetTask(
            async_submission.task_id);
        if (async_task &&
            async_task->GetState() != cyxwiz::TaskState::Pending &&
            async_task->GetState() != cyxwiz::TaskState::Running) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    Check(async_task && async_task->GetState() == cyxwiz::TaskState::Completed,
          "task-backed pipeline execution should complete successfully");
    // Simulate a hidden editor. Other work can fill the entire history before
    // it next polls for its pipeline's result.
    auto& history = cyxwiz::AsyncTaskManager::Instance();
    Check(async_submission.task == async_task, "submission holds the dispatched task");
    for (int i = 0; i < 1000 && history.HasActiveTasks(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Check(!history.HasActiveTasks(), "pipeline retired before history churn");
    async_task.reset();
    for (int i = 0; i < 101; ++i)
        history.RunHere("background work", [](cyxwiz::LambdaTask&) {});
    Check(history.GetFinishedTaskCount() == 100 && !history.GetTask(async_submission.task_id),
          "pipeline aged out of bounded history");
    async_task = async_submission.task;
    Check(async_task && async_task->GetState() == cyxwiz::TaskState::Completed &&
              async_task->GetId() == async_submission.task_id,
          "consumer still sees its completed pipeline after eviction");
    const auto async_snapshot = async_submission.tracker->GetSnapshot();
    Check(async_snapshot.node_states.at(6001) ==
              cyxwiz::PipelineNodeExecutionEvent::Completed &&
              async_snapshot.node_states.at(6002) ==
              cyxwiz::PipelineNodeExecutionEvent::Completed,
          "task-backed pipeline should expose completed per-node lifecycle states");
    Check(registry.GetArrowDataset("ds_operator_StandardScaler_6002") != nullptr,
          "task-backed pipeline should publish its runtime output");
    cyxwiz::PipelineExecutionSnapshot editor_snapshot;
    const auto& tracker = async_submission.tracker;
    Check(tracker->ReadEditorSnapshot(editor_snapshot, false) &&
              editor_snapshot.node_states == async_snapshot.node_states,
          "first editor read sees all recorded nodes");
    Check(!tracker->ReadEditorSnapshot(editor_snapshot, false), "unchanged editor frame skips copying maps");
    Check(tracker->ReadEditorSnapshot(editor_snapshot, true), "terminal frame always gets a snapshot");
    const auto finished_status = async_task->GetStatusMessage();
    Check(async_submission.executor->ExecutePipeline(async_pipeline_json), "reuse executor without a task");
    Check(async_task->GetStatusMessage() == finished_status && !tracker->ReadEditorSnapshot(editor_snapshot, false),
          "standalone reuse does not report to a finished task or editor");
    tracker->Record(6002, cyxwiz::PipelineNodeExecutionEvent::Error, "test failure");
    Check(tracker->ReadEditorSnapshot(editor_snapshot, false) &&
              editor_snapshot.node_status.at(6002) == "test failure",
          "next event wakes the editor and carries the diagnostic");

    const std::string acf_json =
        R"({"nodes":[)"
        R"({"id":201,"type":"DataInput","name":"TSInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":202,"type":"ACFNode","name":"ACF","parameters":{)"
        R"("signal_col":"signal","max_lag":"3"}})"
        R"(],"links":[{"start_node":201,"end_node":202}]})";

    cyxwiz::PipelineExecutor acf_executor;
    Check(acf_executor.ExecutePipeline(acf_json),
          "PipelineExecutor routes ACFNode through PipelineOperatorFactory: " +
              acf_executor.GetLastError());

    auto acf_output = registry.GetArrowDataset("ds_operator_ACFNode_202");
    Check(acf_output != nullptr, "ACF operator output dataset is registered");
    auto acf_table = acf_output->GetArrowTable();
    Check(acf_table != nullptr, "ACF operator output table exists");
    Check(acf_table->num_rows() == 4,
          "ACF operator emits max_lag + 1 rows");
    Check(acf_table->schema()->GetFieldIndex("acf") >= 0,
          "ACF operator output has acf column");

    const std::string decision_tree_json =
        R"({"nodes":[)"
        R"({"id":210,"type":"DataInput","name":"TreeInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":211,"type":"DecisionTreeClassifier","name":"Tree","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"pred",)"
        R"("max_depth":"2","criterion":"gini","model_path":")" +
        JsonEscapePath(decision_tree_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":210,"end_node":211}]})";

    cyxwiz::PipelineExecutor decision_tree_executor;
    Check(decision_tree_executor.ExecutePipeline(decision_tree_json),
          "PipelineExecutor routes DecisionTreeClassifier through "
          "PipelineOperatorFactory: " +
              decision_tree_executor.GetLastError());

    auto decision_tree_output =
        registry.GetArrowDataset("ds_operator_DecisionTreeClassifier_211");
    Check(decision_tree_output != nullptr,
          "DecisionTreeClassifier operator output dataset is registered");
    auto decision_tree_table = decision_tree_output->GetArrowTable();
    Check(decision_tree_table != nullptr,
          "DecisionTreeClassifier operator output table exists");
    Check(decision_tree_table->num_rows() == 4,
          "DecisionTreeClassifier operator preserves row count");
    Check(decision_tree_table->schema()->GetFieldIndex("pred") >= 0,
          "DecisionTreeClassifier operator appends prediction column");
    Check(ReadNumericValue(decision_tree_table, "pred", 0) == 0.0,
          "DecisionTreeClassifier predicts the first training row");
    Check(ReadNumericValue(decision_tree_table, "pred", 3) == 1.0,
          "DecisionTreeClassifier predicts the last training row");
    Check(fs::exists(decision_tree_model_path),
          "DecisionTreeClassifier model_path should write a model artifact");

    const std::string tree_predictor_json =
        R"({"nodes":[)"
        R"({"id":222,"type":"DataInput","name":"PredictInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":223,"type":"TreeModelPredictor","name":"TreePredict","parameters":{)"
        R"("model_path":")" +
        JsonEscapePath(decision_tree_model_path.string()) +
        R"(","feature_cols":"x,z","prediction_col":"loaded_pred"}})"
        R"(],"links":[{"start_node":222,"end_node":223}]})";

    cyxwiz::PipelineExecutor tree_predictor_executor;
    Check(tree_predictor_executor.ExecutePipeline(tree_predictor_json),
          "PipelineExecutor routes TreeModelPredictor through "
          "PipelineOperatorFactory: " +
              tree_predictor_executor.GetLastError());

    auto tree_predictor_output =
        registry.GetArrowDataset("ds_operator_TreeModelPredictor_223");
    Check(tree_predictor_output != nullptr,
          "TreeModelPredictor operator output dataset is registered");
    auto tree_predictor_table = tree_predictor_output->GetArrowTable();
    Check(tree_predictor_table != nullptr,
          "TreeModelPredictor operator output table exists");
    Check(tree_predictor_table->schema()->GetFieldIndex("loaded_pred") >= 0,
          "TreeModelPredictor operator appends prediction column");
    Check(ReadNumericValue(tree_predictor_table, "loaded_pred", 0) == 0.0,
          "TreeModelPredictor predicts first row from loaded artifact");
    Check(ReadNumericValue(tree_predictor_table, "loaded_pred", 3) == 1.0,
          "TreeModelPredictor predicts last row from loaded artifact");

    const std::string random_forest_json =
        R"({"nodes":[)"
        R"({"id":212,"type":"DataInput","name":"ForestInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":213,"type":"RandomForestClassifier","name":"Forest","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"rf_pred",)"
        R"("n_estimators":"9","max_depth":"3","max_features":"all","seed":"7",)"
        R"("model_path":")" +
        JsonEscapePath(random_forest_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":212,"end_node":213}]})";

    cyxwiz::PipelineExecutor random_forest_executor;
    Check(random_forest_executor.ExecutePipeline(random_forest_json),
          "PipelineExecutor routes RandomForestClassifier through "
          "PipelineOperatorFactory: " +
              random_forest_executor.GetLastError());

    auto random_forest_output =
        registry.GetArrowDataset("ds_operator_RandomForestClassifier_213");
    Check(random_forest_output != nullptr,
          "RandomForestClassifier operator output dataset is registered");
    auto random_forest_table = random_forest_output->GetArrowTable();
    Check(random_forest_table != nullptr,
          "RandomForestClassifier operator output table exists");
    Check(random_forest_table->num_rows() == 4,
          "RandomForestClassifier operator preserves row count");
    Check(random_forest_table->schema()->GetFieldIndex("rf_pred") >= 0,
          "RandomForestClassifier operator appends prediction column");
    Check(ReadNumericValue(random_forest_table, "rf_pred", 0) == 0.0,
          "RandomForestClassifier predicts the first training row");
    Check(ReadNumericValue(random_forest_table, "rf_pred", 3) == 1.0,
          "RandomForestClassifier predicts the last training row");
    Check(fs::exists(random_forest_model_path),
          "RandomForestClassifier model_path should write a model artifact");

    const std::string gradient_boosting_json =
        R"({"nodes":[)"
        R"({"id":218,"type":"DataInput","name":"BoostInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":219,"type":"GradientBoostingClassifier","name":"Boost","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"gb_pred",)"
        R"("n_estimators":"30","learning_rate":"0.4","max_depth":"2",)"
        R"("model_path":")" +
        JsonEscapePath(gradient_boosting_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":218,"end_node":219}]})";

    cyxwiz::PipelineExecutor gradient_boosting_executor;
    Check(gradient_boosting_executor.ExecutePipeline(gradient_boosting_json),
          "PipelineExecutor routes GradientBoostingClassifier through "
          "PipelineOperatorFactory: " +
              gradient_boosting_executor.GetLastError());

    auto gradient_boosting_output =
        registry.GetArrowDataset("ds_operator_GradientBoostingClassifier_219");
    Check(gradient_boosting_output != nullptr,
          "GradientBoostingClassifier operator output dataset is registered");
    auto gradient_boosting_table = gradient_boosting_output->GetArrowTable();
    Check(gradient_boosting_table != nullptr,
          "GradientBoostingClassifier operator output table exists");
    Check(gradient_boosting_table->num_rows() == 4,
          "GradientBoostingClassifier operator preserves row count");
    Check(gradient_boosting_table->schema()->GetFieldIndex("gb_pred") >= 0,
          "GradientBoostingClassifier operator appends prediction column");
    Check(ReadNumericValue(gradient_boosting_table, "gb_pred", 0) == 0.0,
          "GradientBoostingClassifier predicts the first training row");
    Check(ReadNumericValue(gradient_boosting_table, "gb_pred", 3) == 1.0,
          "GradientBoostingClassifier predicts the last training row");
    Check(fs::exists(gradient_boosting_model_path),
          "GradientBoostingClassifier model_path should write a model artifact");

    const std::string naive_bayes_json =
        R"({"nodes":[)"
        R"({"id":9601,"type":"DataInput","name":"BayesInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9602,"type":"NaiveBayesClassifier","name":"Bayes","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"nb_pred",)"
        R"("model_path":")" +
        JsonEscapePath(naive_bayes_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9601,"end_node":9602}]})";

    cyxwiz::PipelineExecutor naive_bayes_executor;
    Check(naive_bayes_executor.ExecutePipeline(naive_bayes_json),
          "PipelineExecutor routes NaiveBayesClassifier through "
          "PipelineOperatorFactory: " +
              naive_bayes_executor.GetLastError());
    auto naive_bayes_output =
        registry.GetArrowDataset("ds_operator_NaiveBayesClassifier_9602");
    auto naive_bayes_table =
        naive_bayes_output ? naive_bayes_output->GetArrowTable() : nullptr;
    Check(naive_bayes_table != nullptr && naive_bayes_table->num_rows() == 4 &&
              naive_bayes_table->schema()->GetFieldIndex("nb_pred") >= 0,
          "NaiveBayesClassifier operator appends its prediction column");
    Check(naive_bayes_table != nullptr &&
              ReadNumericValue(naive_bayes_table, "nb_pred", 0) == 0.0 &&
              ReadNumericValue(naive_bayes_table, "nb_pred", 3) == 1.0,
          "NaiveBayesClassifier predicts the separable training rows");
    Check(fs::exists(naive_bayes_model_path),
          "NaiveBayesClassifier model_path should write a model artifact");
    registry.UnloadDataset("ds_operator_NaiveBayesClassifier_9602");
    fs::remove(naive_bayes_model_path);

    const std::string knn_json =
        R"({"nodes":[)"
        R"({"id":9605,"type":"DataInput","name":"KnnInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9606,"type":"KNNClassifier","name":"Knn","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"knn_pred",)"
        R"("n_neighbors":"1","model_path":")" +
        JsonEscapePath(knn_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9605,"end_node":9606}]})";

    cyxwiz::PipelineExecutor knn_executor;
    Check(knn_executor.ExecutePipeline(knn_json),
          "PipelineExecutor routes KNNClassifier through PipelineOperatorFactory: " +
              knn_executor.GetLastError());
    auto knn_output = registry.GetArrowDataset("ds_operator_KNNClassifier_9606");
    auto knn_table = knn_output ? knn_output->GetArrowTable() : nullptr;
    Check(knn_table != nullptr && knn_table->num_rows() == 4 &&
              ReadNumericValue(knn_table, "knn_pred", 0) == 0.0 &&
              ReadNumericValue(knn_table, "knn_pred", 3) == 1.0,
          "KNNClassifier (k=1) predicts each training row's own class");
    Check(fs::exists(knn_model_path),
          "KNNClassifier model_path should write a model artifact");
    registry.UnloadDataset("ds_operator_KNNClassifier_9606");
    fs::remove(knn_model_path);

    const std::string logistic_json =
        R"({"nodes":[)"
        R"({"id":9609,"type":"DataInput","name":"LogisticInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9610,"type":"LogisticRegressionNode","name":"Logistic","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"lr_pred",)"
        R"("C":"100","model_path":")" +
        JsonEscapePath(logistic_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9609,"end_node":9610}]})";

    cyxwiz::PipelineExecutor logistic_executor;
    Check(logistic_executor.ExecutePipeline(logistic_json),
          "PipelineExecutor routes LogisticRegressionNode through PipelineOperatorFactory: " +
              logistic_executor.GetLastError());
    auto logistic_output = registry.GetArrowDataset("ds_operator_LogisticRegressionNode_9610");
    auto logistic_table = logistic_output ? logistic_output->GetArrowTable() : nullptr;
    Check(logistic_table != nullptr && logistic_table->num_rows() == 4 &&
              ReadNumericValue(logistic_table, "lr_pred", 0) == 0.0 &&
              ReadNumericValue(logistic_table, "lr_pred", 3) == 1.0,
          "LogisticRegressionNode predicts the separable training rows");
    Check(fs::exists(logistic_model_path),
          "LogisticRegressionNode model_path should write a model artifact");
    registry.UnloadDataset("ds_operator_LogisticRegressionNode_9610");
    fs::remove(logistic_model_path);

    const std::string svm_json =
        R"({"nodes":[)"
        R"({"id":9613,"type":"DataInput","name":"SvmInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9614,"type":"SVMClassifier","name":"Svm","parameters":{)"
        R"("target_col":"label","feature_cols":"x,z","prediction_col":"svm_pred",)"
        R"("kernel":"linear","C":"10","model_path":")" +
        JsonEscapePath(svm_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9613,"end_node":9614}]})";

    cyxwiz::PipelineExecutor svm_executor;
    Check(svm_executor.ExecutePipeline(svm_json),
          "PipelineExecutor routes SVMClassifier through PipelineOperatorFactory: " +
              svm_executor.GetLastError());
    auto svm_output = registry.GetArrowDataset("ds_operator_SVMClassifier_9614");
    auto svm_table = svm_output ? svm_output->GetArrowTable() : nullptr;
    Check(svm_table != nullptr && svm_table->num_rows() == 4 &&
              ReadNumericValue(svm_table, "svm_pred", 0) == 0.0 &&
              ReadNumericValue(svm_table, "svm_pred", 3) == 1.0,
          "SVMClassifier predicts the separable training rows");
    Check(fs::exists(svm_model_path),
          "SVMClassifier model_path should write a model artifact");
    registry.UnloadDataset("ds_operator_SVMClassifier_9614");
    fs::remove(svm_model_path);

    // SVR on the 4-row table: x, z -> label as a number; a linear kernel with
    // a large C fits the straight line within epsilon.
    const std::string svr_json =
        R"({"nodes":[)"
        R"({"id":9617,"type":"DataInput","name":"SvrInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9618,"type":"SVMRegressor","name":"Svr","parameters":{)"
        R"("target_col":"label","feature_cols":"x","prediction_col":"svr_pred",)"
        R"("kernel":"linear","C":"100","epsilon":"0.05","model_path":")" +
        JsonEscapePath(svm_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9617,"end_node":9618}]})";

    cyxwiz::PipelineExecutor svr_executor;
    Check(svr_executor.ExecutePipeline(svr_json),
          "PipelineExecutor routes SVMRegressor through PipelineOperatorFactory: " +
              svr_executor.GetLastError());
    auto svr_output = registry.GetArrowDataset("ds_operator_SVMRegressor_9618");
    auto svr_table = svr_output ? svr_output->GetArrowTable() : nullptr;
    Check(svr_table != nullptr && svr_table->num_rows() == 4 &&
              svr_table->schema()->GetFieldIndex("svr_pred") >= 0 &&
              ReadNumericValue(svr_table, "svr_pred", 0) < 0.5 &&
              ReadNumericValue(svr_table, "svr_pred", 3) > 0.5,
          "SVMRegressor appends a numeric prediction that follows the target");
    Check(fs::exists(svm_model_path),
          "SVMRegressor model_path should write a model artifact");
    registry.UnloadDataset("ds_operator_SVMRegressor_9618");
    fs::remove(svm_model_path);

    // The classic Cox model (TOFIX269 269.2): a time, an event and a feature
    // that shortens the time; the risk rises with it, the Model pin is the
    // saved file and pin 2 the coefficients.
    const fs::path cox_csv_path = fs::temp_directory_path() / "cyxwiz_operator_routing_cox.csv";
    const fs::path cox_model_path = fs::temp_directory_path() / "cyxwiz_operator_routing_cox.cyxclassic.json";
    {
        std::ofstream csv(cox_csv_path, std::ios::binary | std::ios::trunc);
        csv << "x,duration,event\n";
        const double xs[10] = {2.0, 1.5, 1.8, 0.4, 0.9, -0.3, -1.0, 0.1, -1.5, -0.6};
        const double ts[10] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
        const int es[10] = {1, 1, 0, 1, 1, 0, 1, 1, 0, 1};
        for (int i = 0; i < 10; ++i) csv << xs[i] << "," << ts[i] << "," << es[i] << "\n";
    }
    const std::string cox_json =
        R"({"nodes":[)"
        R"({"id":9619,"type":"DataInput","name":"CoxInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(cox_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9620,"type":"CoxModel","name":"Cox","parameters":{)"
        R"("target_col":"duration","event_column":"event","penalizer":"0.01","model_path":")" +
        JsonEscapePath(cox_model_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9619,"end_node":9620}]})";
    cyxwiz::PipelineExecutor cox_executor;
    Check(cox_executor.ExecutePipeline(cox_json),
          "PipelineExecutor routes CoxModel through PipelineOperatorFactory: " + cox_executor.GetLastError());
    auto cox_output = registry.GetArrowDataset("ds_operator_CoxModel_9620");
    auto cox_table = cox_output ? cox_output->GetArrowTable() : nullptr;
    Check(cox_table != nullptr && cox_table->num_rows() == 10 && cox_table->schema()->GetFieldIndex("risk") >= 0 &&
              ReadNumericValue(cox_table, "risk", 0) > ReadNumericValue(cox_table, "risk", 8),
          "CoxModel appends a risk that rises with the feature that shortens the time");
    auto cox_coefficients = registry.GetArrowDataset("ds_operator_CoxModel_9620_pin2");
    Check(cox_coefficients && cox_coefficients->GetArrowTable() && cox_coefficients->GetArrowTable()->num_rows() == 1 &&
              ReadNumericValue(cox_coefficients->GetArrowTable(), "coefficient", 0) > 0.0,
          "CoxModel's Coefficients pin gives one row per feature");
    Check(fs::exists(cox_model_path), "CoxModel model_path should write a model artifact");
    registry.UnloadDataset("ds_operator_CoxModel_9620");
    registry.UnloadDataset("ds_operator_CoxModel_9620_pin2");

    const std::string bad_cox_json =
        R"({"nodes":[)"
        R"({"id":9621,"type":"DataInput","name":"CoxInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(cox_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9622,"type":"CoxModel","name":"BadCox","parameters":{)"
        R"("target_col":"duration","event_column":"x"}})"
        R"(],"links":[{"start_node":9621,"end_node":9622}]})";
    cyxwiz::PipelineExecutor bad_cox_executor;
    Check(!bad_cox_executor.ExecutePipeline(bad_cox_json) &&
              bad_cox_executor.GetLastError().find("other than 0 and 1") != std::string::npos,
          "CoxModel refuses an event column that is not 0 / 1, in words: " + bad_cox_executor.GetLastError());
    fs::remove(cox_model_path);
    fs::remove(cox_csv_path);

    const std::string missing_tree_predictor_model_json =
        R"({"nodes":[)"
        R"({"id":224,"type":"DataInput","name":"PredictInput","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":225,"type":"TreeModelPredictor","name":"MissingModel","parameters":{}})"
        R"(],"links":[{"start_node":224,"end_node":225}]})";

    cyxwiz::PipelineExecutor missing_tree_predictor_model_executor;
    Check(!missing_tree_predictor_model_executor.ExecutePipeline(
              missing_tree_predictor_model_json),
          "TreeModelPredictor missing model_path should fail validation");
    Check(missing_tree_predictor_model_executor.GetLastError().find(
              "missing required parameter 'model_path'") != std::string::npos,
          "TreeModelPredictor missing model_path validation should be specific: " +
              missing_tree_predictor_model_executor.GetLastError());

    const std::string missing_acf_signal_json =
        R"({"nodes":[)"
        R"({"id":203,"type":"DataInput","name":"TSInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":204,"type":"ACFNode","name":"ACF","parameters":{}})"
        R"(],"links":[{"start_node":203,"end_node":204}]})";

    cyxwiz::PipelineExecutor missing_acf_signal_executor;
    Check(!missing_acf_signal_executor.ExecutePipeline(
              missing_acf_signal_json),
          "ACFNode missing signal_col should fail validation");
    Check(missing_acf_signal_executor.GetLastError().find(
              "missing required parameter 'signal_col'") !=
              std::string::npos,
          "ACFNode missing signal_col validation should be specific: " +
              missing_acf_signal_executor.GetLastError());

    const std::string bad_acf_max_lag_json =
        R"({"nodes":[)"
        R"({"id":381,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":382,"type":"ACFNode","name":"BadACFLag","parameters":{)"
        R"("signal_col":"signal","max_lag":"0"}})"
        R"(],"links":[{"start_node":381,"end_node":382}]})";

    cyxwiz::PipelineExecutor bad_acf_max_lag_executor;
    Check(!bad_acf_max_lag_executor.ExecutePipeline(bad_acf_max_lag_json),
          "ACFNode zero max_lag should fail validation");
    Check(bad_acf_max_lag_executor.GetLastError().find(
              "ACFNode max_lag must be an integer >= -1 except 0") !=
              std::string::npos,
          "ACFNode max_lag validation should be specific: " +
              bad_acf_max_lag_executor.GetLastError());

    const std::string bad_pacf_lags_json =
        R"({"nodes":[)"
        R"({"id":383,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":384,"type":"PACFNode","name":"BadPACFLags","parameters":{)"
        R"("signal_col":"signal","lags":"0"}})"
        R"(],"links":[{"start_node":383,"end_node":384}]})";

    cyxwiz::PipelineExecutor bad_pacf_lags_executor;
    Check(!bad_pacf_lags_executor.ExecutePipeline(bad_pacf_lags_json),
          "PACFNode zero lags should fail validation");
    Check(bad_pacf_lags_executor.GetLastError().find(
              "PACFNode lags must be an integer >= -1 except 0") !=
              std::string::npos,
          "PACFNode lags validation should be specific: " +
              bad_pacf_lags_executor.GetLastError());

    const std::string bad_time_series_split_ratio_json =
        R"({"nodes":[)"
        R"({"id":334,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":335,"type":"TimeSeriesSplit","name":"BadSplit","parameters":{)"
        R"("train_ratio":"wide"}})"
        R"(],"links":[{"start_node":334,"end_node":335}]})";

    cyxwiz::PipelineExecutor bad_time_series_split_ratio_executor;
    Check(!bad_time_series_split_ratio_executor.ExecutePipeline(
              bad_time_series_split_ratio_json),
          "TimeSeriesSplit malformed train_ratio should fail validation");
    Check(bad_time_series_split_ratio_executor.GetLastError().find(
              "TimeSeriesSplit train_ratio must be a number between") !=
              std::string::npos,
          "TimeSeriesSplit malformed train_ratio error should be specific: " +
              bad_time_series_split_ratio_executor.GetLastError());

    const std::string bad_time_series_split_sum_json =
        R"({"nodes":[)"
        R"({"id":501,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":502,"type":"TimeSeriesSplit","name":"BadSplitSum","parameters":{)"
        R"("train_ratio":"0.8","val_ratio":"0.3","test_ratio":"0.1"}})"
        R"(],"links":[{"start_node":501,"end_node":502}]})";

    cyxwiz::PipelineExecutor bad_time_series_split_sum_executor;
    Check(!bad_time_series_split_sum_executor.ExecutePipeline(
              bad_time_series_split_sum_json),
          "TimeSeriesSplit invalid ratio sum should fail validation");
    Check(bad_time_series_split_sum_executor.GetLastError().find(
              "TimeSeriesSplit ratios must sum to 1.0") !=
              std::string::npos,
          "TimeSeriesSplit ratio-sum validation should be specific: " +
              bad_time_series_split_sum_executor.GetLastError());

    const std::string bad_time_series_split_train_zero_json =
        R"({"nodes":[)"
        R"({"id":503,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":504,"type":"TimeSeriesSplit","name":"BadSplitTrainZero","parameters":{)"
        R"("train_ratio":"0","val_ratio":"0.5","test_ratio":"0.5"}})"
        R"(],"links":[{"start_node":503,"end_node":504}]})";

    cyxwiz::PipelineExecutor bad_time_series_split_train_zero_executor;
    Check(!bad_time_series_split_train_zero_executor.ExecutePipeline(
              bad_time_series_split_train_zero_json),
          "TimeSeriesSplit zero train_ratio should fail validation");
    Check(bad_time_series_split_train_zero_executor.GetLastError().find(
              "TimeSeriesSplit train_ratio must be > 0") !=
              std::string::npos,
          "TimeSeriesSplit train_ratio cross-field validation should be specific: " +
              bad_time_series_split_train_zero_executor.GetLastError());

    const std::string typed_file_input_json =
        R"({"nodes":[)"
        R"({"id":133,"type":"FileInput","name":"LegacyFile","parameters":{)"
        R"("path":")" + JsonEscapePath(csv_path.string()) +
        R"("}},)"
        R"({"id":134,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":133,"end_node":134}]})";

    cyxwiz::PipelineExecutor typed_file_input_executor;
    Check(typed_file_input_executor.ExecutePipeline(typed_file_input_json),
          "FileInput should execute through typed CSVFile dispatch: " +
              typed_file_input_executor.GetLastError());
    auto typed_file_input_result = registry.GetArrowDataset("ds_select_134");
    Check(typed_file_input_result != nullptr,
          "typed FileInput downstream output dataset is registered");
    auto typed_file_input_table = typed_file_input_result->GetArrowTable();
    Check(typed_file_input_table != nullptr,
          "typed FileInput downstream output table exists");
    Check(typed_file_input_table->schema()->GetFieldIndex("x") >= 0,
          "typed FileInput should feed SelectColumns");

    const std::string explicit_file_input_format_json =
        R"({"nodes":[)"
        R"({"id":423,"type":"FileInput","name":"ExplicitFile","parameters":{)"
        R"("path":")" + JsonEscapePath(csv_path.string()) +
        R"(","format":" CSV "}},)"
        R"({"id":424,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":"y"}})"
        R"(],"links":[{"start_node":423,"end_node":424}]})";

    cyxwiz::PipelineExecutor explicit_file_input_format_executor;
    Check(explicit_file_input_format_executor.ExecutePipeline(
              explicit_file_input_format_json),
          "FileInput explicit CSV format should execute through CSV loader: " +
              explicit_file_input_format_executor.GetLastError());
    auto explicit_file_input_format_result =
        registry.GetArrowDataset("ds_select_424");
    Check(explicit_file_input_format_result != nullptr,
          "FileInput explicit format downstream output dataset is registered");

    const std::string bad_file_input_format_json =
        R"({"nodes":[)"
        R"({"id":425,"type":"FileInput","name":"BadFileFormat","parameters":{)"
        R"("path":")" + JsonEscapePath(csv_path.string()) +
        R"(","format":"json"}},)"
        R"({"id":426,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":425,"end_node":426}]})";

    cyxwiz::PipelineExecutor bad_file_input_format_executor;
    Check(!bad_file_input_format_executor.ExecutePipeline(
              bad_file_input_format_json),
          "FileInput json format should fail validation until JSON loading is real");
    Check(bad_file_input_format_executor.GetLastError().find(
              "FileInput format 'json' is not supported") != std::string::npos,
          "FileInput json format validation should be specific: " +
              bad_file_input_format_executor.GetLastError());

    const std::string excel_input_json =
        R"({"nodes":[)"
        R"({"id":427,"type":"ExcelInput","name":"Excel","parameters":{)"
        R"("path":"ignored.xlsx"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor excel_input_executor;
    Check(!excel_input_executor.ExecutePipeline(excel_input_json),
          "ExcelInput should fail closed until Excel loading is real");
    Check(excel_input_executor.GetLastError().find(
              "Excel input loading is not implemented") != std::string::npos,
          "ExcelInput fail-closed error should be specific: " +
              excel_input_executor.GetLastError());

    const std::string json_file_json =
        R"({"nodes":[)"
        R"({"id":428,"type":"JSONFile","name":"JSON","parameters":{)"
        R"("file_path":"ignored.json"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor json_file_executor;
    Check(!json_file_executor.ExecutePipeline(json_file_json),
          "JSONFile should fail closed until JSON loading is real");
    Check(json_file_executor.GetLastError().find(
              "JSON file loading is not implemented") != std::string::npos,
          "JSONFile fail-closed error should be specific: " +
              json_file_executor.GetLastError());

    const std::string sql_query_json =
        R"({"nodes":[)"
        R"({"id":429,"type":"SQLQuery","name":"SQL","parameters":{)"
        R"("query":"SELECT 1"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor sql_query_executor;
    Check(!sql_query_executor.ExecutePipeline(sql_query_json),
          "an older source-shaped SQLQuery node (no input, no contract) is not executed");
    // Central validation stops it first: the SQL step needs an input table.
    // An unversioned SQL node that does have an input is rejected by contract
    // in CheckSqlStep.
    Check(sql_query_executor.GetLastError().find("requires an input connection") !=
              std::string::npos,
          "the older source-shaped SQLQuery rejection is specific: " +
              sql_query_executor.GetLastError());

    const std::string rest_api_json =
        R"({"nodes":[)"
        R"({"id":431,"type":"RESTAPISource","name":"REST","parameters":{)"
        R"("url":"https://example.invalid/data.json","method":"GET"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor rest_api_executor;
    Check(!rest_api_executor.ExecutePipeline(rest_api_json),
          "RESTAPISource should fail closed until REST loading is real");
    Check(rest_api_executor.GetLastError().find(
              "REST API loading is not implemented") != std::string::npos,
          "RESTAPISource fail-closed error should be specific: " +
              rest_api_executor.GetLastError());

    const std::string unsupported_json =
        R"({"nodes":[)"
        R"({"id":3,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":4,"type":"FeatureImportanceNode","name":"Importance","parameters":{}})"
        R"(],"links":[{"start_node":3,"end_node":4}]})";

    cyxwiz::PipelineExecutor unsupported_executor;
    Check(!unsupported_executor.ExecutePipeline(unsupported_json),
          "FeatureImportanceNode should fail closed in PipelineExecutor");
    Check(unsupported_executor.GetLastError().find(
              "feature-importance graph execution is not implemented") !=
              std::string::npos,
          "FeatureImportanceNode fail-closed error should come from runtime capabilities: " +
              unsupported_executor.GetLastError());

    struct RepresentativeFailClosedCase {
        const char* node_type;
        bool source_node;
    };

    // TOFIX134 retired VisualizeData: reject the old type, without requiring
    // it to remain in the live node capability registry.
    auto retired_graph = nlohmann::json::parse(unsupported_json);
    retired_graph["nodes"][1]["type"] = "VisualizeData";
    retired_graph["nodes"][1]["name"] = "Retired visualizer";
    cyxwiz::PipelineExecutor retired_visualizer;
    Check(!retired_visualizer.ExecutePipeline(retired_graph.dump()),
          "Retired VisualizeData should remain rejected");
    Check(retired_visualizer.GetLastError().find("VisualizeData") != std::string::npos,
          "Retired visualizer rejection should identify its type");

    const RepresentativeFailClosedCase representative_fail_closed_nodes[] = {
        {"TrainTestSplit", false},
        {"FeatureImportanceNode", false},
        {"Normalize", false},
        {"OneHotEncode", false},
        {"Spectrogram", false},
        {"MelSpectrogram", false},
        {"MFCC", false},
        {"ReLU", false},
        {"Sigmoid", false},
        {"Tanh", false},
        {"Softmax", false},
        {"GELU", false},
        {"LeakyReLU", false},
        {"MSELoss", false},
        {"CrossEntropyLoss", false},
        {"BCELoss", false},
        {"BCEWithLogits", false},
        {"L1Loss", false},
        {"SmoothL1Loss", false},
        {"HuberLoss", false},
        {"NLLLoss", false},
        {"SGD", false},
        {"Adam", false},
        {"AdamW", false},
        {"Add", false},
        {"Multiply", false},
        {"Average", false},
        {"Constant", false},
        {"Lambda", false},
        {"Parameter", false},
        {"Reshape", false},
        {"View", false},
        {"Permute", false},
        {"Split", false},
        {"Squeeze", false},
        {"Unsqueeze", false},
        {"TensorAbs", false},
        {"TensorClip", false},
        {"TensorExp", false},
        {"TensorLog", false},
        {"TensorPow", false},
        {"TensorSign", false},
        {"TensorSqrt", false},
        {"TensorMean", false},
        {"TensorSum", false},
        {"TensorMax", false},
        {"TensorMin", false},
        {"TensorProd", false},
        {"TensorStd", false},
        {"TensorVar", false},
        {"TensorDot", false},
        {"TensorBatchMatMul", false},
        {"TensorBroadcastTo", false},
        {"TensorExpand", false},
        {"TensorIndexSelect", false},
        {"TensorLogicalMask", false},
        {"Embedding", false},
        {"SignalSlider", false},
        {"SineWave", false},
        {"StepSignal", false},
        {"RampSignal", false},
        {"SignalScope", false},
        {"QualityAnalyzer", false},
        {"TableSplitter", false},
        {"ExportExcel", false},
        {"NamedEntityRecognizer", false},
        {"ImageFolderDataset", true},
        {"AugmentationPreset", false},
        {"TSVFile", false},
        {"TXTFile", false},
        {"ARFFFile", false},
        {"FeatherFile", false},
        {"ArrowIPCFile", false},
        {"NumPyFile", false},
        {"ImageCSVDataset", false},
        {"StreamingDataset", false},
        {"FashionMNISTDataset", false},
        {"CIFAR100Dataset", false},
        {"TimeSeriesCSV", false},
        {"TextCorpusDataset", false},
    };

    int fail_closed_id = 900;
    for (const auto& fail_closed_case : representative_fail_closed_nodes) {
        const char* node_type = fail_closed_case.node_type;
        const char* expected_reason =
            cyxwiz::ResolvePipelineFailClosedReason(node_type);
        Check(expected_reason != nullptr,
              std::string(node_type) +
                  " should have central fail-closed reason");

        const std::string fail_closed_json = fail_closed_case.source_node
            ? R"({"nodes":[{"id":)" + std::to_string(fail_closed_id) +
                  R"(,"type":")" + node_type +
                  R"(","name":")" + node_type +
                  R"(","parameters":{}}],"links":[]})"
            : R"({"nodes":[)"
                  R"({"id":)" + std::to_string(fail_closed_id) +
                  R"(,"type":"DataInput","name":"Input","parameters":{)"
                  R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
                  R"(","type":"csv","has_header":"true"}},)"
                  R"({"id":)" + std::to_string(fail_closed_id + 1) +
                  R"(,"type":")" + node_type +
                  R"(","name":")" + node_type +
                  R"(","parameters":{}})"
                  R"(],"links":[{"start_node":)" + std::to_string(fail_closed_id) +
                  R"(,"end_node":)" + std::to_string(fail_closed_id + 1) + R"(}]})";

        cyxwiz::PipelineExecutor fail_closed_executor;
        Check(!fail_closed_executor.ExecutePipeline(fail_closed_json),
              std::string(node_type) +
                  " should fail closed in PipelineExecutor");
        Check(fail_closed_executor.GetLastError().find(expected_reason) !=
                  std::string::npos,
              std::string(node_type) +
                  " should use central fail-closed runtime reason: " +
                  fail_closed_executor.GetLastError());
        fail_closed_id += 2;
    }

    {
        // TOFIX134 P2.3 (bbf6843f) retired VisualizeData for the Plot node:
        // it has no runtime-capability entry and a pipeline using it fails.
        Check(cyxwiz::ResolvePipelineFailClosedReason("VisualizeData") == nullptr,
              "retired VisualizeData should have no fail-closed capability entry");
        const std::string retired_json =
            R"({"nodes":[)"
            R"({"id":)" + std::to_string(fail_closed_id) +
            R"(,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":)" + std::to_string(fail_closed_id + 1) +
            R"(,"type":"VisualizeData","name":"VisualizeData","parameters":{}})"
            R"(],"links":[{"start_node":)" + std::to_string(fail_closed_id) +
            R"(,"end_node":)" + std::to_string(fail_closed_id + 1) + R"(}]})";
        cyxwiz::PipelineExecutor retired_executor;
        Check(!retired_executor.ExecutePipeline(retired_json),
              "retired VisualizeData should fail closed in PipelineExecutor");
        Check(retired_executor.GetLastError().find(
                  "unsupported node type 'VisualizeData'") != std::string::npos,
              "retired VisualizeData should be named as an unsupported node type: " +
                  retired_executor.GetLastError());
    }

    struct SequenceVocabularyExecutableCase {
        const char* node_type;
        const char* name;
        const char* column;
        const char* expected_first_value;
    };

    const SequenceVocabularyExecutableCase sequence_vocabulary_cases[] = {
        {"TokenVocabulary", "Token Vocabulary", "tokens", "[PAD]"},
        {"POSVocabulary", "POS Vocabulary", "pos_tags", "[PAD]"},
        {"NERTagVocabulary", "NER Tag Vocabulary", "ner_tags", "O"},
    };

    const fs::path sequence_vocab_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_sequence_vocab.csv";
    fs::remove(sequence_vocab_csv_path);
    {
        std::ofstream csv(sequence_vocab_csv_path);
        csv << "tokens,pos_tags,ner_tags\n";
        csv << "\"John Smith\",\"NNP NNP\",\"B-PER I-PER\"\n";
        csv << "\"London Monday\",\"NNP NNP\",\"B-LOC O\"\n";
    }

    int sequence_vocab_id = 430;
    for (const auto& sequence_vocab_case : sequence_vocabulary_cases) {
        const std::string sequence_vocab_json =
            R"({"nodes":[)"
            R"({"id":)" + std::to_string(sequence_vocab_id) +
            R"(,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(sequence_vocab_csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":)" + std::to_string(sequence_vocab_id + 1) +
            R"(,"type":")" + sequence_vocab_case.node_type +
            R"(","name":")" + sequence_vocab_case.name +
            R"(","parameters":{)"
            R"("column":")" + sequence_vocab_case.column +
            R"(","min_frequency":"1","max_size":"0"}})"
            R"(],"links":[{"start_node":)" + std::to_string(sequence_vocab_id) +
            R"(,"end_node":)" + std::to_string(sequence_vocab_id + 1) + R"(}]})";

        cyxwiz::PipelineExecutor sequence_vocab_executor;
        Check(sequence_vocab_executor.ExecutePipeline(sequence_vocab_json),
              std::string(sequence_vocab_case.node_type) +
                  " should build a sequence vocabulary table: " +
                  sequence_vocab_executor.GetLastError());
        auto vocab_output = registry.GetArrowDataset(
            "ds_sequence_vocab_" + std::to_string(sequence_vocab_id + 1));
        Check(vocab_output != nullptr,
              std::string(sequence_vocab_case.node_type) +
                  " output dataset is registered");
        auto vocab_table = vocab_output->GetArrowTable();
        Check(vocab_table != nullptr && vocab_table->num_columns() == 2,
              std::string(sequence_vocab_case.node_type) +
                  " output vocabulary table exists");
        Check(ReadStringValue(vocab_table, "value", 0) ==
                  sequence_vocab_case.expected_first_value,
              std::string(sequence_vocab_case.node_type) +
                  " output should use deterministic vocabulary ordering");
        sequence_vocab_id += 2;
    }

    const std::string sequence_vocab_missing_column_json =
        R"({"nodes":[)"
        R"({"id":438,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(sequence_vocab_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":439,"type":"TokenVocabulary","name":"Bad Vocabulary","parameters":{)"
        R"("column":"missing"}})"
        R"(],"links":[{"start_node":438,"end_node":439}]})";
    cyxwiz::PipelineExecutor sequence_vocab_missing_column_executor;
    Check(!sequence_vocab_missing_column_executor.ExecutePipeline(
              sequence_vocab_missing_column_json),
          "TokenVocabulary missing input column should fail schema validation");
    Check(sequence_vocab_missing_column_executor.GetLastError().find(
              "TokenVocabulary: column 'missing' not found") != std::string::npos,
          "TokenVocabulary missing column error should be specific: " +
              sequence_vocab_missing_column_executor.GetLastError());

    const std::string ner_sequence_builder_json =
        R"({"nodes":[)"
        R"({"id":1440,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(sequence_vocab_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":1441,"type":"NERSequenceBuilder","name":"NER Sequences","parameters":{)"
        R"("token_column":"tokens","pos_column":"pos_tags","tag_column":"ner_tags",)"
        R"("max_sequence_length":"4","ignore_index":"-100"}})"
        R"(],"links":[{"start_node":1440,"end_node":1441}]})";
    cyxwiz::PipelineExecutor ner_sequence_builder_executor;
    Check(ner_sequence_builder_executor.ExecutePipeline(
              ner_sequence_builder_json),
          "NERSequenceBuilder should materialize encoded sequence rows: " +
              ner_sequence_builder_executor.GetLastError());
    auto ner_sequence_output =
        registry.GetArrowDataset("ds_ner_sequence_1441");
    Check(ner_sequence_output != nullptr,
          "NERSequenceBuilder output dataset is registered");
    auto ner_sequence_table = ner_sequence_output->GetArrowTable();
    Check(ner_sequence_table != nullptr &&
              ner_sequence_table->num_columns() == 5,
          "NERSequenceBuilder output table should expose encoded sequence columns");
    Check(ReadStringValue(ner_sequence_table, "attention_mask", 0) ==
              "1 1 0 0",
          "NERSequenceBuilder should pad attention masks to max_sequence_length");
    Check(ReadNumericValue(ner_sequence_table, "sequence_length", 0) == 2.0,
          "NERSequenceBuilder reports the sentence's real tokens (2 in 4 slots), as the batcher counts them: " +
              std::to_string(ReadNumericValue(ner_sequence_table, "sequence_length", 0)));

    const fs::path bad_ner_sequence_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_bad_ner_sequence.csv";
    fs::remove(bad_ner_sequence_csv_path);
    {
        std::ofstream csv(bad_ner_sequence_csv_path);
        csv << "tokens,pos_tags,ner_tags\n";
        csv << "\"John Smith\",\"NNP\",\"B-PER I-PER\"\n";
    }
    const std::string bad_ner_sequence_builder_json =
        R"({"nodes":[)"
        R"({"id":1442,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(bad_ner_sequence_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":1443,"type":"NERSequenceBuilder","name":"Bad NER Sequences","parameters":{)"
        R"("token_column":"tokens","pos_column":"pos_tags","tag_column":"ner_tags"}})"
        R"(],"links":[{"start_node":1442,"end_node":1443}]})";
    cyxwiz::PipelineExecutor bad_ner_sequence_builder_executor;
    Check(!bad_ner_sequence_builder_executor.ExecutePipeline(
              bad_ner_sequence_builder_json),
          "NERSequenceBuilder should reject sequence rows with mismatched POS lengths");
    Check(bad_ner_sequence_builder_executor.GetLastError().find(
              "POS tag count must match token count") != std::string::npos,
          "NERSequenceBuilder mismatch error should be specific: " +
              bad_ner_sequence_builder_executor.GetLastError());
    fs::remove(bad_ner_sequence_csv_path);
    fs::remove(sequence_vocab_csv_path);

    const std::string missing_parameter_json =
        R"({"nodes":[)"
        R"({"id":5,"type":"DataInput","name":"MissingPath","parameters":{)"
        R"("source_type":"FILE","type":"CSV"}},)"
        R"({"id":6,"type":"StandardScaler","name":"Scale","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":5,"end_node":6}]})";

    cyxwiz::PipelineExecutor missing_parameter_executor;
    Check(!missing_parameter_executor.ExecutePipeline(missing_parameter_json),
          "DataInput missing file_path should fail validation");
    Check(missing_parameter_executor.GetLastError().find(
              "missing required parameter 'file_path'") != std::string::npos,
          "missing file_path validation should be specific: " +
              missing_parameter_executor.GetLastError());

    const std::string unsupported_source_json =
        R"({"nodes":[)"
        R"({"id":7,"type":"DataInput","name":"BadSource","parameters":{)"
        R"("source_type":"database","file_path":"ignored.csv"}},)"
        R"({"id":8,"type":"StandardScaler","name":"Scale","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":7,"end_node":8}]})";

    cyxwiz::PipelineExecutor unsupported_source_executor;
    Check(!unsupported_source_executor.ExecutePipeline(unsupported_source_json),
          "DataInput unsupported source_type should fail validation");
    Check(unsupported_source_executor.GetLastError().find(
              "source_type 'database' is not supported") != std::string::npos,
          "unsupported source_type validation should be specific: " +
              unsupported_source_executor.GetLastError());

    const std::string bad_data_input_type_json =
        R"({"nodes":[)"
        R"({"id":196,"type":"DataInput","name":"BadType","parameters":{)"
        R"("source_type":"file","file_path":"ignored.arff","type":"arff"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor bad_data_input_type_executor;
    Check(!bad_data_input_type_executor.ExecutePipeline(
              bad_data_input_type_json),
          "DataInput unsupported file type should fail validation");
    Check(bad_data_input_type_executor.GetLastError().find(
              "DataInput type 'arff' is not supported") !=
              std::string::npos,
          "DataInput unsupported file type error should be specific: " +
              bad_data_input_type_executor.GetLastError());

    const std::string bad_data_input_json_type_json =
        R"({"nodes":[)"
        R"({"id":427,"type":"DataInput","name":"BadJsonType","parameters":{)"
        R"("source_type":"file","file_path":"ignored.json","type":"json"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor bad_data_input_json_type_executor;
    Check(!bad_data_input_json_type_executor.ExecutePipeline(
              bad_data_input_json_type_json),
          "DataInput plain JSON (not JSON Lines) must fail");
    Check(bad_data_input_json_type_executor.GetLastError().find(
              "only JSON Lines is supported") !=
              std::string::npos,
          "DataInput plain JSON error should point to JSON Lines: " +
              bad_data_input_json_type_executor.GetLastError());

    const std::string bad_data_input_excel_type_json =
        R"({"nodes":[)"
        R"({"id":428,"type":"DataInput","name":"BadExcelType","parameters":{)"
        R"("source_type":"file","file_path":"ignored.xlsx","type":"excel"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor bad_data_input_excel_type_executor;
    Check(!bad_data_input_excel_type_executor.ExecutePipeline(
              bad_data_input_excel_type_json),
          "DataInput excel type should fail validation until Excel loading is real");
    Check(bad_data_input_excel_type_executor.GetLastError().find(
              "DataInput type 'excel' is not supported") !=
              std::string::npos,
          "DataInput excel type validation should be specific: " +
              bad_data_input_excel_type_executor.GetLastError());

    const std::string data_input_file_type_alias_json =
        R"({"nodes":[)"
        R"({"id":429,"type":"DataInput","name":"FileTypeAlias","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","file_type":"CSV","has_header":"true"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor data_input_file_type_alias_executor;
    Check(data_input_file_type_alias_executor.ExecutePipeline(
              data_input_file_type_alias_json),
          "DataInput file_type alias should load through the CSV path: " +
              data_input_file_type_alias_executor.GetLastError());
    auto alias_input = registry.GetArrowDataset("ds_datainput_429");
    Check(alias_input != nullptr,
          "DataInput file_type alias should register output dataset");
    Check(alias_input->GetNumRows() == 3,
          "DataInput file_type alias should preserve CSV row count");

    const std::string migration_default_alias_json =
        R"({"nodes":[)"
        R"({"id":432,"type":"DataInput","name":"MigratedInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","file_type":"auto","has_header":"true"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor migration_default_alias_executor;
    Check(migration_default_alias_executor.ExecutePipeline(
              migration_default_alias_json),
          "DataInput concrete legacy format should win over canonical auto: " +
              migration_default_alias_executor.GetLastError());
    auto migrated_alias_input =
        registry.GetArrowDataset("ds_datainput_432");
    Check(migrated_alias_input != nullptr &&
              migrated_alias_input->GetNumRows() == 3,
          "DataInput auto/concrete migration state should load the dataset");

    const std::string bad_data_input_file_type_alias_json =
        R"({"nodes":[)"
        R"({"id":430,"type":"DataInput","name":"BadFileTypeAlias","parameters":{)"
        R"("source_type":"file","file_path":"ignored.xlsx","file_type":"excel"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor bad_data_input_file_type_alias_executor;
    Check(!bad_data_input_file_type_alias_executor.ExecutePipeline(
              bad_data_input_file_type_alias_json),
          "DataInput unsupported file_type alias should fail validation");
    Check(bad_data_input_file_type_alias_executor.GetLastError().find(
              "DataInput file_type 'excel' is not supported") !=
              std::string::npos,
          "DataInput unsupported file_type alias error should be specific: " +
              bad_data_input_file_type_alias_executor.GetLastError());

    const std::string conflicting_data_input_type_alias_json =
        R"({"nodes":[)"
        R"({"id":431,"type":"DataInput","name":"ConflictingFileType","parameters":{)"
        R"("source_type":"file","file_path":"ignored.csv","type":"csv","file_type":"parquet"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor conflicting_data_input_type_alias_executor;
    Check(!conflicting_data_input_type_alias_executor.ExecutePipeline(
              conflicting_data_input_type_alias_json),
          "DataInput conflicting type aliases should fail validation");
    Check(conflicting_data_input_type_alias_executor.GetLastError().find(
              "DataInput type and file_type disagree") != std::string::npos,
          "DataInput conflicting type alias error should be specific: " +
              conflicting_data_input_type_alias_executor.GetLastError());

    const std::string unsupported_ml_dataset_source_json =
        R"({"nodes":[)"
        R"({"id":360,"type":"DataInput","name":"PlannedMLDataset","parameters":{)"
        R"("source_type":"ml_dataset","ml_dataset_type":"mnist"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor unsupported_ml_dataset_source_executor;
    Check(!unsupported_ml_dataset_source_executor.ExecutePipeline(
              unsupported_ml_dataset_source_json),
          "DataInput ml_dataset source should fail validation");
    Check(unsupported_ml_dataset_source_executor.GetLastError().find(
              "DataInput source_type 'ml_dataset' is not supported") !=
              std::string::npos,
          "DataInput ml_dataset source error should be specific: " +
              unsupported_ml_dataset_source_executor.GetLastError());

    const std::string unsupported_folder_category_json =
        R"({"nodes":[)"
        R"({"id":361,"type":"DataInput","name":"AudioFolder","parameters":{)"
        R"("source_type":"folder","folder_path":"ignored","file_category":"audio"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor unsupported_folder_category_executor;
    Check(!unsupported_folder_category_executor.ExecutePipeline(
              unsupported_folder_category_json),
          "DataInput folder source should fail validation on PipelineExecutor");
    Check(unsupported_folder_category_executor.GetLastError().find(
              "DataInput source_type 'folder' is not supported") != std::string::npos,
          "DataInput folder source error should be specific: " +
              unsupported_folder_category_executor.GetLastError());

    const std::string bad_skip_rows_json =
        R"({"nodes":[)"
        R"({"id":9,"type":"DataInput","name":"BadSkipRows","parameters":{)"
        R"("source_type":"file","file_path":"ignored.csv","type":"csv","skip_rows":"nope"}},)"
        R"({"id":10,"type":"StandardScaler","name":"Scale","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":9,"end_node":10}]})";

    cyxwiz::PipelineExecutor bad_skip_rows_executor;
    Check(!bad_skip_rows_executor.ExecutePipeline(bad_skip_rows_json),
          "DataInput bad skip_rows should fail validation");
    Check(bad_skip_rows_executor.GetLastError().find(
              "skip_rows must be a non-negative integer") != std::string::npos,
          "bad skip_rows validation should be specific: " +
              bad_skip_rows_executor.GetLastError());

    const std::string uppercase_file_bad_skip_rows_json =
        R"({"nodes":[)"
        R"({"id":333,"type":"DataInput","name":"BadUpperFileSkipRows","parameters":{)"
        R"("source_type":"FILE","file_path":"ignored.csv","type":"csv","skip_rows":"nope"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor uppercase_file_bad_skip_rows_executor;
    Check(!uppercase_file_bad_skip_rows_executor.ExecutePipeline(
              uppercase_file_bad_skip_rows_json),
          "DataInput uppercase FILE bad skip_rows should fail validation");
    Check(uppercase_file_bad_skip_rows_executor.GetLastError().find(
              "skip_rows must be a non-negative integer") != std::string::npos,
          "DataInput uppercase FILE bad skip_rows validation should be "
          "specific: " +
              uppercase_file_bad_skip_rows_executor.GetLastError());

    const std::string bad_has_header_json =
        R"({"nodes":[)"
        R"({"id":327,"type":"DataInput","name":"BadHeaderFlag","parameters":{)"
        R"("source_type":"file","file_path":"ignored.csv","type":"csv","has_header":"maybe"}},)"
        R"({"id":328,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":327,"end_node":328}]})";

    cyxwiz::PipelineExecutor bad_has_header_executor;
    Check(!bad_has_header_executor.ExecutePipeline(bad_has_header_json),
          "DataInput malformed has_header should fail validation");
    Check(bad_has_header_executor.GetLastError().find(
              "DataInput: 'has_header' must be 'true' or 'false'") !=
              std::string::npos,
          "DataInput has_header validation should be specific: " +
              bad_has_header_executor.GetLastError());

    const std::string bad_window_json =
        R"({"nodes":[)"
        R"({"id":13,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":14,"type":"TSWindow","name":"BadWindow","parameters":{)"
        R"("value_col":"x","input_width":"0","shift":"1"}})"
        R"(],"links":[{"start_node":13,"end_node":14}]})";

    cyxwiz::PipelineExecutor bad_window_executor;
    Check(!bad_window_executor.ExecutePipeline(bad_window_json),
          "TSWindow bad input_width should fail validation");
    Check(bad_window_executor.GetLastError().find(
              "TSWindow input_width must be an integer >= 1") != std::string::npos,
          "bad TSWindow validation should be specific: " +
              bad_window_executor.GetLastError());

    const std::string unsupported_stride_json =
        R"({"nodes":[)"
        R"({"id":211,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":212,"type":"TSWindow","name":"UnsupportedStride","parameters":{)"
        R"("value_col":"x","input_width":"2","shift":"1","stride":"2"}})"
        R"(],"links":[{"start_node":211,"end_node":212}]})";

    cyxwiz::PipelineExecutor unsupported_stride_executor;
    Check(!unsupported_stride_executor.ExecutePipeline(unsupported_stride_json),
          "TSWindow unsupported stride should fail validation");
    Check(unsupported_stride_executor.GetLastError().find(
              "TSWindow stride values other than 1 are not supported") !=
              std::string::npos,
          "unsupported TSWindow stride validation should be specific: " +
              unsupported_stride_executor.GetLastError());

    const std::string bad_text_tokenizer_lowercase_json =
        R"({"nodes":[)"
        R"({"id":300,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":301,"type":"TextTokenizer","name":"BadTokenizer","parameters":{)"
        R"("text_col":"phrase","lowercase":"maybe"}})"
        R"(],"links":[{"start_node":300,"end_node":301}]})";

    cyxwiz::PipelineExecutor bad_text_tokenizer_lowercase_executor;
    Check(!bad_text_tokenizer_lowercase_executor.ExecutePipeline(
              bad_text_tokenizer_lowercase_json),
          "TextTokenizer malformed lowercase should fail validation");
    Check(bad_text_tokenizer_lowercase_executor.GetLastError().find(
              "TextTokenizer: 'lowercase' must be 'true' or 'false'") !=
              std::string::npos,
          "TextTokenizer lowercase validation should be specific: " +
              bad_text_tokenizer_lowercase_executor.GetLastError());

    const std::string bad_text_tokenizer_type_json =
        R"({"nodes":[)"
        R"({"id":360,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":361,"type":"TextTokenizer","name":"BadTokenizerType","parameters":{)"
        R"("text_col":"phrase","tokenizer_type":"9"}})"
        R"(],"links":[{"start_node":360,"end_node":361}]})";

    cyxwiz::PipelineExecutor bad_text_tokenizer_type_executor;
    Check(!bad_text_tokenizer_type_executor.ExecutePipeline(
              bad_text_tokenizer_type_json),
          "TextTokenizer unsupported tokenizer_type should fail validation");
    // tokenizer_type 4 (WordPiece) became a supported native family, so an
    // out-of-range family is the build-independent central rejection now.
    Check(bad_text_tokenizer_type_executor.GetLastError().find(
              "TextTokenizer tokenizer_type '9' is not supported by PipelineExecutor") !=
              std::string::npos,
          "TextTokenizer tokenizer_type validation should be central and specific: " +
              bad_text_tokenizer_type_executor.GetLastError());

    const std::string bad_word_embeddings_architecture_json =
        R"({"nodes":[)"
        R"({"id":362,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":363,"type":"WordEmbeddings","name":"BadWordModel","parameters":{)"
        R"("source":"word2vec","text_col":"phrase","architecture":"glove"}})"
        R"(],"links":[{"start_node":362,"end_node":363}]})";

    cyxwiz::PipelineExecutor bad_word_embeddings_architecture_executor;
    Check(!bad_word_embeddings_architecture_executor.ExecutePipeline(
              bad_word_embeddings_architecture_json),
          "WordEmbeddings unsupported architecture should fail validation");
    Check(bad_word_embeddings_architecture_executor.GetLastError().find("architecture") != std::string::npos &&
              bad_word_embeddings_architecture_executor.GetLastError().find("glove") != std::string::npos,
          "WordEmbeddings architecture validation should be central and specific: " +
              bad_word_embeddings_architecture_executor.GetLastError());

    const std::string bad_word_embeddings_unseen_json =
        R"({"nodes":[)"
        R"({"id":364,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":365,"type":"WordEmbeddings","name":"BadUnseenWords","parameters":{)"
        R"("source":"fasttext","text_col":"phrase","unseen_words":"guess"}})"
        R"(],"links":[{"start_node":364,"end_node":365}]})";
    cyxwiz::PipelineExecutor bad_word_embeddings_unseen_executor;
    Check(!bad_word_embeddings_unseen_executor.ExecutePipeline(bad_word_embeddings_unseen_json) &&
              bad_word_embeddings_unseen_executor.GetLastError().find("unseen_words") != std::string::npos,
          "WordEmbeddings unseen_words validation should be central and specific: " +
              bad_word_embeddings_unseen_executor.GetLastError());

    const std::string bad_linear_regression_intercept_json =
        R"({"nodes":[)"
        R"({"id":302,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":303,"type":"LinearRegressionNode","name":"BadLinearRegression","parameters":{)"
        R"("feature_cols":"x","target_col":"y","fit_intercept":"maybe"}})"
        R"(],"links":[{"start_node":302,"end_node":303}]})";

    cyxwiz::PipelineExecutor bad_linear_regression_intercept_executor;
    Check(!bad_linear_regression_intercept_executor.ExecutePipeline(
              bad_linear_regression_intercept_json),
          "LinearRegression malformed fit_intercept should fail validation");
    Check(bad_linear_regression_intercept_executor.GetLastError().find(
              "LinearRegression: 'fit_intercept' must be 'true' or 'false'") !=
              std::string::npos,
          "LinearRegression fit_intercept validation should be specific: " +
              bad_linear_regression_intercept_executor.GetLastError());

    const std::string regression_model_e2e_json =
        R"({"nodes":[)"
        R"({"id":9201,"type":"DataInput","name":"Regression Data","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9202,"type":"LinearRegressionNode","name":"Fit Linear","parameters":{)"
        R"("feature_cols":"x","target_col":"y","fit_intercept":"true"}},)"
        R"({"id":9203,"type":"RegressionModelPredictor","name":"Score Linear","parameters":{)"
        R"("prediction_col":"scored_y"}})"
        R"(],"links":[)"
        R"({"start_node":9201,"end_node":9202,"start_pin_index":0,"end_pin_index":0},)"
        R"({"start_node":9202,"end_node":9203,"start_pin_index":0,"end_pin_index":0},)"
        R"({"start_node":9202,"end_node":9203,"start_pin_index":1,"end_pin_index":1})"
        R"(]})";

    cyxwiz::PipelineExecutor regression_model_e2e_executor;
    regression_model_e2e_executor.SetArtifactRoot(
        regression_artifact_root.string());
    Check(regression_model_e2e_executor.ExecutePipeline(
              regression_model_e2e_json),
          "fitted regression Model output should route into prediction: " +
              regression_model_e2e_executor.GetLastError());
    auto regression_predictions =
        registry.GetArrowDataset("ds_operator_RegressionModelPredictor_9203");
    Check(regression_predictions != nullptr,
          "regression predictor should register its scored Arrow table");
    Check(std::abs(ReadNumericValue(
                       regression_predictions->GetArrowTable(),
                       "scored_y", 2) - 30.0) < 1e-4,
          "E2E fitted model should score using the learned equation");
    size_t regression_artifact_count = 0;
    if (fs::exists(regression_artifact_root)) {
        for (const auto& entry :
             fs::recursive_directory_iterator(regression_artifact_root)) {
            if (entry.is_regular_file() &&
                entry.path().extension() == ".json") {
                ++regression_artifact_count;
            }
        }
    }
    Check(regression_artifact_count == 1,
          "regression fit should create one project-owned Model artifact");

    // Classic Model Predictor (TOFIX145): the Model pin, then the saved file.
    const fs::path classic_artifact_root =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_classic_artifacts";
    fs::remove_all(classic_artifact_root);
    const std::string classic_model_pin_json =
        R"({"nodes":[)"
        R"({"id":9211,"type":"DataInput","name":"Labelled","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9212,"type":"NaiveBayesClassifier","name":"Fit NB","parameters":{"target_col":"label"}},)"
        R"({"id":9213,"type":"ClassicModelPredictor","name":"Score NB","parameters":{"prediction_col":"scored"}})"
        R"(],"links":[)"
        R"({"start_node":9211,"end_node":9212,"start_pin_index":0,"end_pin_index":0},)"
        R"({"start_node":9211,"end_node":9213,"start_pin_index":0,"end_pin_index":0},)"
        R"({"start_node":9212,"end_node":9213,"start_pin_index":1,"end_pin_index":1})"
        R"(]})";
    cyxwiz::PipelineExecutor classic_model_pin_executor;
    classic_model_pin_executor.SetArtifactRoot(classic_artifact_root.string());
    Check(classic_model_pin_executor.ExecutePipeline(classic_model_pin_json),
          "a classic Model output should route into the Classic Model Predictor: " +
              classic_model_pin_executor.GetLastError());
    auto classic_scored = registry.GetArrowDataset("ds_operator_ClassicModelPredictor_9213");
    Check(classic_scored != nullptr, "Classic Model Predictor should register its scored table");
    Check(ReadNumericValue(classic_scored->GetArrowTable(), "scored", 0) == 0.0 &&
              ReadNumericValue(classic_scored->GetArrowTable(), "scored", 3) == 1.0,
          "Classic Model Predictor should score with the fitted naive Bayes model");
    fs::path classic_saved_model;
    for (const auto& entry : fs::recursive_directory_iterator(classic_artifact_root)) {
        if (entry.is_regular_file() && entry.path().string().find(".cyxclassic.json") != std::string::npos)
            classic_saved_model = entry.path();
    }
    Check(!classic_saved_model.empty(), "the naive Bayes fit should save its model");

    const std::string classic_saved_file_json =
        R"({"nodes":[)"
        R"({"id":9214,"type":"DataInput","name":"New rows","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9215,"type":"ClassicModelPredictor","name":"Score saved","parameters":{"model_path":")" +
        JsonEscapePath(classic_saved_model.string()) + R"("}})"
        R"(],"links":[{"start_node":9214,"end_node":9215,"start_pin_index":0,"end_pin_index":0}]})";
    cyxwiz::PipelineExecutor classic_saved_file_executor;
    Check(classic_saved_file_executor.ExecutePipeline(classic_saved_file_json),
          "Classic Model Predictor should load a saved model file: " + classic_saved_file_executor.GetLastError());
    auto classic_saved_scored = registry.GetArrowDataset("ds_operator_ClassicModelPredictor_9215");
    Check(classic_saved_scored != nullptr &&
              ReadNumericValue(classic_saved_scored->GetArrowTable(), "prediction", 3) == 1.0,
          "the saved model should score like the one from the Model pin");

    const std::string classic_no_model_json =
        R"({"nodes":[)"
        R"({"id":9216,"type":"DataInput","name":"Rows","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(decision_tree_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9217,"type":"ClassicModelPredictor","name":"No model","parameters":{}})"
        R"(],"links":[{"start_node":9216,"end_node":9217,"start_pin_index":0,"end_pin_index":0}]})";
    cyxwiz::PipelineExecutor classic_no_model_executor;
    Check(!classic_no_model_executor.ExecutePipeline(classic_no_model_json) &&
              classic_no_model_executor.GetLastError().find("Model output") != std::string::npos,
          "Classic Model Predictor without a model should say how to give it one: " +
              classic_no_model_executor.GetLastError());
    registry.UnloadDataset("ds_operator_ClassicModelPredictor_9213");
    registry.UnloadDataset("ds_operator_ClassicModelPredictor_9215");
    fs::remove_all(classic_artifact_root);

    // Word Embeddings (TOFIX152): pin 0 is the vectors table, pin 1 the input
    // rows with their mean vectors; each downstream link reads its own pin.
    const fs::path word_vectors_dir = fs::temp_directory_path() / "cyxwiz_pipeline_executor_word_vectors";
    fs::remove_all(word_vectors_dir);
    fs::create_directories(word_vectors_dir);
    const fs::path word_vectors_file = word_vectors_dir / "small.vec";
    std::ofstream(word_vectors_file) << "3 2\nthe 1 2\nparis 3 5\nlondon -1 0.5\n";
    const fs::path word_text_csv = word_vectors_dir / "texts.csv";
    std::ofstream(word_text_csv) << "text\nthe paris\nlondon\nthe\nnothing here\n";
    const fs::path word_vectors_saved = word_vectors_dir / "saved.vec";
    const std::string word_embeddings_json =
        R"({"nodes":[)"
        R"({"id":9401,"type":"DataInput","name":"Texts","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(word_text_csv.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9402,"type":"WordEmbeddings","name":"Vectors","parameters":{"vectors_file":")" +
        JsonEscapePath(word_vectors_file.string()) + R"(","text_col":"text","row_vectors":"true","vectors_path":")" +
        JsonEscapePath(word_vectors_saved.string()) + R"("}},)"
        R"({"id":9403,"type":"RowCountCheck","name":"Words","parameters":{"check_name":"words","expected_rows":"3"}},)"
        R"({"id":9404,"type":"RowCountCheck","name":"Rows","parameters":{"check_name":"rows","expected_rows":"4"}})"
        R"(],"links":[)"
        R"({"start_node":9401,"end_node":9402,"start_pin_index":0,"end_pin_index":0},)"
        R"({"start_node":9402,"end_node":9403,"start_pin_index":0,"end_pin_index":0},)"
        R"({"start_node":9402,"end_node":9404,"start_pin_index":1,"end_pin_index":0})"
        R"(]})";
    cyxwiz::PipelineExecutor word_embeddings_executor;
    Check(word_embeddings_executor.ExecutePipeline(word_embeddings_json),
          "Word Embeddings should run with both output pins routed: " + word_embeddings_executor.GetLastError());
    auto word_rows = registry.GetArrowDataset("ds_operator_RowCountCheck_9404");
    Check(word_rows != nullptr && word_rows->GetArrowTable()->GetColumnByName("emb_1") != nullptr &&
              word_rows->GetArrowTable()->num_rows() == 4,
          "the node linked to the Rows pin should get the rows with their mean vectors");
    auto word_table = registry.GetArrowDataset("ds_operator_RowCountCheck_9403");
    Check(word_table != nullptr && word_table->GetArrowTable()->GetColumnByName("word") != nullptr,
          "the node linked to the Vectors pin should get the vectors table");
    Check(word_embeddings_executor.NodePinResults().count({9402, 1}) == 1,
          "the Rows table is published for pin 1");
    Check(fs::exists(word_vectors_saved), "Word Embeddings saves its vectors");
    registry.UnloadDataset("ds_operator_RowCountCheck_9403");
    registry.UnloadDataset("ds_operator_RowCountCheck_9404");
    registry.UnloadDataset("ds_operator_WordEmbeddings_9402");
    registry.UnloadDataset("ds_operator_WordEmbeddings_9402_pin1");
    fs::remove_all(word_vectors_dir);

    const std::string bad_linear_regression_feature_type_json =
        R"({"nodes":[)"
        R"({"id":405,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":406,"type":"LinearRegressionNode","name":"BadLinearFeature","parameters":{)"
        R"("feature_cols":"phrase","target_col":"y"}})"
        R"(],"links":[{"start_node":405,"end_node":406}]})";

    cyxwiz::PipelineExecutor bad_linear_regression_feature_type_executor;
    Check(!bad_linear_regression_feature_type_executor.ExecutePipeline(
              bad_linear_regression_feature_type_json),
          "LinearRegression string feature_cols should fail schema validation");
    Check(bad_linear_regression_feature_type_executor.GetLastError().find(
              "LinearRegressionNode: feature column 'phrase' must be numeric") !=
              std::string::npos,
          "LinearRegression feature_cols validation should be specific: " +
              bad_linear_regression_feature_type_executor.GetLastError());

    const std::string bad_polynomial_regression_feature_type_json =
        R"({"nodes":[)"
        R"({"id":701,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":702,"type":"PolynomialRegressionNode","name":"BadPolyFeature","parameters":{)"
        R"("feature_col":"phrase","target_col":"y","degree":"2"}})"
        R"(],"links":[{"start_node":701,"end_node":702}]})";

    cyxwiz::PipelineExecutor bad_polynomial_regression_feature_type_executor;
    Check(!bad_polynomial_regression_feature_type_executor.ExecutePipeline(
              bad_polynomial_regression_feature_type_json),
          "PolynomialRegressionNode string feature_col should fail schema validation");
    Check(bad_polynomial_regression_feature_type_executor.GetLastError().find(
              "PolynomialRegressionNode: feature column 'phrase' must be numeric") !=
              std::string::npos,
          "PolynomialRegressionNode feature_col validation should be specific: " +
              bad_polynomial_regression_feature_type_executor.GetLastError());

    const std::string bad_exp_smoothing_damped_json =
        R"({"nodes":[)"
        R"({"id":304,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":305,"type":"ExponentialSmoothing","name":"BadSmoothing","parameters":{)"
        R"("signal_col":"signal","method":"holt","damped":"maybe"}})"
        R"(],"links":[{"start_node":304,"end_node":305}]})";

    cyxwiz::PipelineExecutor bad_exp_smoothing_damped_executor;
    Check(!bad_exp_smoothing_damped_executor.ExecutePipeline(
              bad_exp_smoothing_damped_json),
          "ExponentialSmoothing malformed damped should fail validation");
    Check(bad_exp_smoothing_damped_executor.GetLastError().find(
              "ExponentialSmoothing: 'damped' must be 'true' or 'false'") !=
              std::string::npos,
          "ExponentialSmoothing damped validation should be specific: " +
              bad_exp_smoothing_damped_executor.GetLastError());

    const std::string bad_standard_scaler_mean_json =
        R"({"nodes":[)"
        R"({"id":306,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":307,"type":"StandardScaler","name":"BadScaler","parameters":{)"
        R"("columns":"x","with_mean":"maybe"}})"
        R"(],"links":[{"start_node":306,"end_node":307}]})";

    cyxwiz::PipelineExecutor bad_standard_scaler_mean_executor;
    Check(!bad_standard_scaler_mean_executor.ExecutePipeline(
              bad_standard_scaler_mean_json),
          "StandardScaler malformed with_mean should fail validation");
    Check(bad_standard_scaler_mean_executor.GetLastError().find(
              "StandardScaler: 'with_mean' must be 'true' or 'false'") !=
              std::string::npos,
          "StandardScaler with_mean validation should be specific: " +
              bad_standard_scaler_mean_executor.GetLastError());

    const std::string bad_standard_scaler_column_type_json =
        R"({"nodes":[)"
        R"({"id":407,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":408,"type":"StandardScaler","name":"BadScalerColumn","parameters":{)"
        R"("columns":"phrase","with_mean":"true"}})"
        R"(],"links":[{"start_node":407,"end_node":408}]})";

    cyxwiz::PipelineExecutor bad_standard_scaler_column_type_executor;
    Check(!bad_standard_scaler_column_type_executor.ExecutePipeline(
              bad_standard_scaler_column_type_json),
          "StandardScaler string columns should fail schema validation");
    Check(bad_standard_scaler_column_type_executor.GetLastError().find(
              "StandardScaler: column 'phrase' must be numeric") !=
              std::string::npos,
          "StandardScaler columns validation should be specific: " +
              bad_standard_scaler_column_type_executor.GetLastError());

    const std::string bad_standard_scaler_label_col_json =
        R"({"nodes":[)"
        R"({"id":411,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":412,"type":"StandardScaler","name":"BadScalerLabel","parameters":{)"
        R"("label_col":"missing","with_mean":"true"}})"
        R"(],"links":[{"start_node":411,"end_node":412}]})";

    cyxwiz::PipelineExecutor bad_standard_scaler_label_col_executor;
    Check(!bad_standard_scaler_label_col_executor.ExecutePipeline(
              bad_standard_scaler_label_col_json),
          "StandardScaler missing label_col should fail schema validation");
    Check(bad_standard_scaler_label_col_executor.GetLastError().find(
              "StandardScaler: label column 'missing' not found") !=
              std::string::npos,
          "StandardScaler label_col validation should be specific: " +
              bad_standard_scaler_label_col_executor.GetLastError());

    const std::string bad_minmax_scaler_column_type_json =
        R"({"nodes":[)"
        R"({"id":703,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":704,"type":"MinMaxScaler","name":"BadMinMaxColumn","parameters":{)"
        R"("columns":"phrase","feature_range_min":"0","feature_range_max":"1"}})"
        R"(],"links":[{"start_node":703,"end_node":704}]})";

    cyxwiz::PipelineExecutor bad_minmax_scaler_column_type_executor;
    Check(!bad_minmax_scaler_column_type_executor.ExecutePipeline(
              bad_minmax_scaler_column_type_json),
          "MinMaxScaler string columns should fail schema validation");
    Check(bad_minmax_scaler_column_type_executor.GetLastError().find(
              "MinMaxScaler: column 'phrase' must be numeric") !=
              std::string::npos,
          "MinMaxScaler columns validation should be specific: " +
              bad_minmax_scaler_column_type_executor.GetLastError());

    // The Hypothesis Test node (TOFIX129 D3) names a column its input lacks.
    {
        const std::string json =
            R"({"nodes":[)"
            R"({"id":9401,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":9402,"type":"HypothesisTest","name":"Bad","parameters":{"question":"one_value","values":"no_such_column"}})"
            R"(],"links":[{"start_node":9401,"end_node":9402}]})";
        cyxwiz::PipelineExecutor test_executor;
        Check(!test_executor.ExecutePipeline(json), "HypothesisTest on a missing column should fail");
        Check(test_executor.GetLastError().find("HypothesisTest") != std::string::npos &&
                  test_executor.GetLastError().find("no_such_column") != std::string::npos,
              "HypothesisTest missing-column error should name it: " + test_executor.GetLastError());
    }

    // The Cross-Validation / Learning Curves nodes (TOFIX129 D4) refuse settings Train could not use.
    for (const auto& [type, params, word] : {std::tuple{"CrossValidationNode", R"({"folds":"1"})", "folds"},
                                             std::tuple{"LearningCurvesNode", R"({"train_sizes":"50%"})", "train_sizes"}}) {
        const std::string json =
            R"({"nodes":[)"
            R"({"id":9411,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":9412,"type":")" + std::string(type) + R"(","name":"Bad","parameters":)" + params + "}"
            R"(],"links":[{"start_node":9411,"end_node":9412}]})";
        cyxwiz::PipelineExecutor folds_executor;
        Check(!folds_executor.ExecutePipeline(json), std::string(type) + " with bad settings should fail");
        Check(folds_executor.GetLastError().find(word) != std::string::npos,
              std::string(type) + " error should name the setting: " + folds_executor.GetLastError());
    }

    // The fitted transforms of TOFIX129 D2 refuse a text column, as Min-Max does.
    {
        int id = 9301;
        for (const std::string node : {"MaxAbsScaler", "QuantileTransform", "PowerTransform"}) {
            const std::string json =
                R"({"nodes":[)"
                R"({"id":)" + std::to_string(id) + R"(,"type":"DataInput","name":"Input","parameters":{)"
                R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
                R"(","type":"csv","has_header":"true"}},)"
                R"({"id":)" + std::to_string(id + 1) + R"(,"type":")" + node + R"(","name":"Bad","parameters":{"columns":"phrase"}})"
                R"(],"links":[{"start_node":)" + std::to_string(id) + R"(,"end_node":)" + std::to_string(id + 1) + "}]}";
            cyxwiz::PipelineExecutor transform_executor;
            Check(!transform_executor.ExecutePipeline(json), node + " string columns should fail schema validation");
            Check(transform_executor.GetLastError().find(node + ": column 'phrase' must be numeric") != std::string::npos,
                  node + " columns validation should be specific: " + transform_executor.GetLastError());
            id += 2;
        }
    }

    const std::string bad_robust_scaler_centering_json =
        R"({"nodes":[)"
        R"({"id":308,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":309,"type":"RobustScaler","name":"BadRobust","parameters":{)"
        R"("columns":"x","with_centering":"maybe"}})"
        R"(],"links":[{"start_node":308,"end_node":309}]})";

    cyxwiz::PipelineExecutor bad_robust_scaler_centering_executor;
    Check(!bad_robust_scaler_centering_executor.ExecutePipeline(
              bad_robust_scaler_centering_json),
          "RobustScaler malformed with_centering should fail validation");
    Check(bad_robust_scaler_centering_executor.GetLastError().find(
              "RobustScaler: 'with_centering' must be 'true' or 'false'") !=
              std::string::npos,
          "RobustScaler with_centering validation should be specific: " +
              bad_robust_scaler_centering_executor.GetLastError());

    const std::string bad_robust_scaler_quantile_json =
        R"({"nodes":[)"
        R"({"id":336,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":337,"type":"RobustScaler","name":"BadRobustQuantile","parameters":{)"
        R"("quantile_min":"wide"}})"
        R"(],"links":[{"start_node":336,"end_node":337}]})";

    cyxwiz::PipelineExecutor bad_robust_scaler_quantile_executor;
    Check(!bad_robust_scaler_quantile_executor.ExecutePipeline(
              bad_robust_scaler_quantile_json),
          "RobustScaler malformed quantile_min should fail validation");
    Check(bad_robust_scaler_quantile_executor.GetLastError().find(
              "RobustScaler quantile_min must be a number between") !=
              std::string::npos,
          "RobustScaler malformed quantile_min error should be specific: " +
              bad_robust_scaler_quantile_executor.GetLastError());

    const std::string bad_robust_scaler_quantile_order_json =
        R"({"nodes":[)"
        R"({"id":505,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":506,"type":"RobustScaler","name":"BadRobustQuantileOrder","parameters":{)"
        R"("quantile_min":"80","quantile_max":"20"}})"
        R"(],"links":[{"start_node":505,"end_node":506}]})";

    cyxwiz::PipelineExecutor bad_robust_scaler_quantile_order_executor;
    Check(!bad_robust_scaler_quantile_order_executor.ExecutePipeline(
              bad_robust_scaler_quantile_order_json),
          "RobustScaler inverted quantiles should fail validation");
    Check(bad_robust_scaler_quantile_order_executor.GetLastError().find(
              "RobustScaler quantile_min must be less than quantile_max") !=
              std::string::npos,
          "RobustScaler quantile ordering validation should be specific: " +
              bad_robust_scaler_quantile_order_executor.GetLastError());

    const std::string bad_target_encoder_smoothing_json =
        R"({"nodes":[)"
        R"({"id":373,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":374,"type":"TargetEncoder","name":"BadTargetSmoothing","parameters":{)"
        R"("columns":"category","target_col":"y","smoothing":"-1"}})"
        R"(],"links":[{"start_node":373,"end_node":374}]})";

    cyxwiz::PipelineExecutor bad_target_encoder_smoothing_executor;
    Check(!bad_target_encoder_smoothing_executor.ExecutePipeline(
              bad_target_encoder_smoothing_json),
          "TargetEncoder negative smoothing should fail validation");
    Check(bad_target_encoder_smoothing_executor.GetLastError().find(
              "TargetEncoder smoothing must be a number greater than or equal to") !=
              std::string::npos,
          "TargetEncoder smoothing validation should be specific: " +
              bad_target_encoder_smoothing_executor.GetLastError());

    const std::string bad_target_encoder_column_type_json =
        R"({"nodes":[)"
        R"({"id":409,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":410,"type":"TargetEncoder","name":"BadTargetColumn","parameters":{)"
        R"("columns":"x","target_col":"y"}})"
        R"(],"links":[{"start_node":409,"end_node":410}]})";

    cyxwiz::PipelineExecutor bad_target_encoder_column_type_executor;
    Check(!bad_target_encoder_column_type_executor.ExecutePipeline(
              bad_target_encoder_column_type_json),
          "TargetEncoder numeric categorical columns should fail schema validation");
    Check(bad_target_encoder_column_type_executor.GetLastError().find(
              "TargetEncoder: categorical column 'x' must be string/large_string") !=
              std::string::npos,
          "TargetEncoder columns validation should be specific: " +
              bad_target_encoder_column_type_executor.GetLastError());

    const std::string bad_outlier_threshold_json =
        R"({"nodes":[)"
        R"({"id":375,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":376,"type":"OutlierDetector","name":"BadOutlierThreshold","parameters":{)"
        R"("columns":"x","threshold":"0"}})"
        R"(],"links":[{"start_node":375,"end_node":376}]})";

    cyxwiz::PipelineExecutor bad_outlier_threshold_executor;
    Check(!bad_outlier_threshold_executor.ExecutePipeline(
              bad_outlier_threshold_json),
          "OutlierDetector zero threshold should fail validation");
    Check(bad_outlier_threshold_executor.GetLastError().find(
              "OutlierDetector threshold must be a number greater than") !=
              std::string::npos,
          "OutlierDetector threshold validation should be specific: " +
              bad_outlier_threshold_executor.GetLastError());

    const std::string uppercase_outlier_method_json =
        R"({"nodes":[)"
        R"({"id":338,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":339,"type":"OutlierDetector","name":"Outliers","parameters":{)"
        R"("method":"IQR","threshold":"1.5"}})"
        R"(],"links":[{"start_node":338,"end_node":339}]})";

    cyxwiz::PipelineExecutor uppercase_outlier_method_executor;
    Check(uppercase_outlier_method_executor.ExecutePipeline(
              uppercase_outlier_method_json),
          "OutlierDetector uppercase IQR method should execute after normalization: " +
              uppercase_outlier_method_executor.GetLastError());
    auto outliers = registry.GetArrowDataset("ds_operator_OutlierDetector_339");
    Check(outliers != nullptr, "OutlierDetector output dataset is registered");
    auto outliers_table = outliers->GetArrowTable();
    Check(outliers_table != nullptr, "OutlierDetector output table exists");
    Check(outliers_table->schema()->GetFieldIndex("is_outlier") >= 0,
          "OutlierDetector output has is_outlier column");

    const std::string outlier_all_columns_json =
        R"({"nodes":[)"
        R"({"id":413,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":414,"type":"OutlierDetector","name":"OutliersAll","parameters":{)"
        R"("columns":"ALL","label_col":"y","method":"iqr","threshold":"1.5"}})"
        R"(],"links":[{"start_node":413,"end_node":414}]})";

    cyxwiz::PipelineExecutor outlier_all_columns_executor;
    Check(outlier_all_columns_executor.ExecutePipeline(outlier_all_columns_json),
          "OutlierDetector columns=ALL should preserve auto-detect semantics: " +
              outlier_all_columns_executor.GetLastError());
    auto outliers_all = registry.GetArrowDataset("ds_operator_OutlierDetector_414");
    Check(outliers_all != nullptr,
          "OutlierDetector columns=ALL output dataset is registered");
    auto outliers_all_table = outliers_all->GetArrowTable();
    Check(outliers_all_table != nullptr,
          "OutlierDetector columns=ALL output table exists");
    Check(outliers_all_table->schema()->GetFieldIndex("is_outlier") >= 0,
          "OutlierDetector columns=ALL output has is_outlier column");

    const std::string bad_pca_center_json =
        R"({"nodes":[)"
        R"({"id":310,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":311,"type":"PCANode","name":"BadPCA","parameters":{)"
        R"("feature_cols":"x,y","center":"maybe"}})"
        R"(],"links":[{"start_node":310,"end_node":311}]})";

    cyxwiz::PipelineExecutor bad_pca_center_executor;
    Check(!bad_pca_center_executor.ExecutePipeline(bad_pca_center_json),
          "PCANode malformed center should fail validation");
    Check(bad_pca_center_executor.GetLastError().find(
              "PCA: 'center' must be 'true' or 'false'") !=
              std::string::npos,
          "PCANode center validation should be specific: " +
              bad_pca_center_executor.GetLastError());

    const std::string bad_lags_json =
        R"({"nodes":[)"
        R"({"id":15,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":16,"type":"TSLag","name":"BadLag","parameters":{)"
        R"("columns":"x","lag_periods":"1,nope,3"}})"
        R"(],"links":[{"start_node":15,"end_node":16}]})";

    cyxwiz::PipelineExecutor bad_lags_executor;
    Check(!bad_lags_executor.ExecutePipeline(bad_lags_json),
          "TSLag bad lag_periods should fail validation");
    Check(bad_lags_executor.GetLastError().find(
              "TSLag lag_periods must be a comma-separated list of integers >= 1") !=
              std::string::npos,
          "bad TSLag validation should be specific: " +
              bad_lags_executor.GetLastError());

    const std::string missing_text_clean_column_json =
        R"({"nodes":[)"
        R"({"id":166,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":167,"type":"TextClean","name":"MissingTextColumn","parameters":{)"
        R"("lowercase":"true"}})"
        R"(],"links":[{"start_node":166,"end_node":167}]})";

    cyxwiz::PipelineExecutor missing_text_clean_column_executor;
    Check(!missing_text_clean_column_executor.ExecutePipeline(
              missing_text_clean_column_json),
          "TextClean missing text_column should fail validation");
    Check(missing_text_clean_column_executor.GetLastError().find(
              "missing required parameter 'text_column'") != std::string::npos,
          "TextClean missing text_column validation should be specific: " +
              missing_text_clean_column_executor.GetLastError());

    const std::string missing_text_tokenize_column_json =
        R"({"nodes":[)"
        R"({"id":168,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":169,"type":"TextTokenize","name":"MissingTokenColumn","parameters":{)"
        R"("method":"word"}})"
        R"(],"links":[{"start_node":168,"end_node":169}]})";

    cyxwiz::PipelineExecutor missing_text_tokenize_column_executor;
    Check(!missing_text_tokenize_column_executor.ExecutePipeline(
              missing_text_tokenize_column_json),
          "TextTokenize missing text_column should fail validation");
    Check(missing_text_tokenize_column_executor.GetLastError().find(
              "missing required parameter 'text_col'") != std::string::npos,
          "TextTokenize missing text_column validation should be specific: " +
              missing_text_tokenize_column_executor.GetLastError());

    const std::string missing_text_vectorize_column_json =
        R"({"nodes":[)"
        R"({"id":170,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":171,"type":"TextVectorize","name":"MissingVectorColumn","parameters":{)"
        R"("method":"count"}})"
        R"(],"links":[{"start_node":170,"end_node":171}]})";

    cyxwiz::PipelineExecutor missing_text_vectorize_column_executor;
    Check(!missing_text_vectorize_column_executor.ExecutePipeline(
              missing_text_vectorize_column_json),
          "TextVectorize missing text_column should fail validation");
    Check(missing_text_vectorize_column_executor.GetLastError().find(
              "missing required parameter 'text_col'") != std::string::npos,
          "TextVectorize missing text_column validation should be specific: " +
              missing_text_vectorize_column_executor.GetLastError());

    const std::string missing_text_tokenizer_text_col_json =
        R"({"nodes":[)"
        R"({"id":312,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":313,"type":"TextTokenizer","name":"MissingTokenizerText","parameters":{)"
        R"("max_length":"8"}})"
        R"(],"links":[{"start_node":312,"end_node":313}]})";

    cyxwiz::PipelineExecutor missing_text_tokenizer_text_col_executor;
    Check(!missing_text_tokenizer_text_col_executor.ExecutePipeline(
              missing_text_tokenizer_text_col_json),
          "TextTokenizer missing text_col should fail validation");
    Check(missing_text_tokenizer_text_col_executor.GetLastError().find(
              "missing required parameter 'text_col'") != std::string::npos,
          "TextTokenizer missing text_col validation should be specific: " +
              missing_text_tokenizer_text_col_executor.GetLastError());

    const std::string missing_linear_regression_target_json =
        R"({"nodes":[)"
        R"({"id":314,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":315,"type":"LinearRegressionNode","name":"MissingTarget","parameters":{)"
        R"("feature_cols":"x"}})"
        R"(],"links":[{"start_node":314,"end_node":315}]})";

    cyxwiz::PipelineExecutor missing_linear_regression_target_executor;
    Check(!missing_linear_regression_target_executor.ExecutePipeline(
              missing_linear_regression_target_json),
          "LinearRegressionNode missing target_col should fail validation");
    Check(missing_linear_regression_target_executor.GetLastError().find(
              "missing required parameter 'target_col'") != std::string::npos,
          "LinearRegressionNode missing target_col validation should be specific: " +
              missing_linear_regression_target_executor.GetLastError());

    const std::string missing_decision_tree_target_json =
        R"({"nodes":[)"
        R"({"id":214,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":215,"type":"DecisionTreeClassifier","name":"MissingTarget","parameters":{)"
        R"("feature_cols":"x,z"}})"
        R"(],"links":[{"start_node":214,"end_node":215}]})";

    cyxwiz::PipelineExecutor missing_decision_tree_target_executor;
    Check(!missing_decision_tree_target_executor.ExecutePipeline(
              missing_decision_tree_target_json),
          "DecisionTreeClassifier missing target_col should fail validation");
    Check(missing_decision_tree_target_executor.GetLastError().find(
              "missing required parameter 'target_col'") != std::string::npos,
          "DecisionTreeClassifier missing target_col validation should be specific: " +
              missing_decision_tree_target_executor.GetLastError());

    const std::string missing_random_forest_target_json =
        R"({"nodes":[)"
        R"({"id":216,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":217,"type":"RandomForestClassifier","name":"MissingTarget","parameters":{)"
        R"("feature_cols":"x,z"}})"
        R"(],"links":[{"start_node":216,"end_node":217}]})";

    cyxwiz::PipelineExecutor missing_random_forest_target_executor;
    Check(!missing_random_forest_target_executor.ExecutePipeline(
              missing_random_forest_target_json),
          "RandomForestClassifier missing target_col should fail validation");
    Check(missing_random_forest_target_executor.GetLastError().find(
              "missing required parameter 'target_col'") != std::string::npos,
          "RandomForestClassifier missing target_col validation should be specific: " +
              missing_random_forest_target_executor.GetLastError());

    const std::string missing_gradient_boosting_target_json =
        R"({"nodes":[)"
        R"({"id":220,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":221,"type":"GradientBoostingClassifier","name":"MissingTarget","parameters":{)"
        R"("feature_cols":"x,z"}})"
        R"(],"links":[{"start_node":220,"end_node":221}]})";

    cyxwiz::PipelineExecutor missing_gradient_boosting_target_executor;
    Check(!missing_gradient_boosting_target_executor.ExecutePipeline(
              missing_gradient_boosting_target_json),
          "GradientBoostingClassifier missing target_col should fail validation");
    Check(missing_gradient_boosting_target_executor.GetLastError().find(
              "missing required parameter 'target_col'") != std::string::npos,
          "GradientBoostingClassifier missing target_col validation should be specific: " +
              missing_gradient_boosting_target_executor.GetLastError());

    // The event column is required by the objective that reads it (the runs
    // above learn classes without one).
    const std::string missing_gradient_boosting_event_json =
        R"({"nodes":[)"
        R"({"id":220,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":221,"type":"GradientBoostingClassifier","name":"MissingEvent","parameters":{)"
        R"("objective":"time_to_event","target_col":"y","feature_cols":"x,z"}})"
        R"(],"links":[{"start_node":220,"end_node":221}]})";

    cyxwiz::PipelineExecutor missing_gradient_boosting_event_executor;
    Check(!missing_gradient_boosting_event_executor.ExecutePipeline(
              missing_gradient_boosting_event_json) &&
              missing_gradient_boosting_event_executor.GetLastError().find(
                  "missing required parameter 'event_column'") != std::string::npos,
          "GradientBoostingClassifier with time to event and no event_column should fail validation: " +
              missing_gradient_boosting_event_executor.GetLastError());

    // A value kept in a field the objective does not show is not read: it
    // stops the objective that reads it and no other.
    for (const bool reads_it : {false, true}) {
        const std::string objective = reads_it ? "time_to_event" : "classes";
        const std::string hidden_value_json =
            R"({"nodes":[)"
            R"({"id":220,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(decision_tree_csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":221,"type":"GradientBoostingClassifier","name":"HiddenValue","parameters":{)"
            R"("objective":")" + objective +
            R"(","target_col":"label","event_column":"label","feature_cols":"x,z",)"
            R"("n_estimators":"2","min_child_weight":"-1"}})"
            R"(],"links":[{"start_node":220,"end_node":221}]})";
        cyxwiz::PipelineExecutor hidden_value_executor;
        const bool ran = hidden_value_executor.ExecutePipeline(hidden_value_json);
        if (!reads_it) {
            Check(ran, "a Min leaf weight the classes objective does not read stops nothing: " +
                           hidden_value_executor.GetLastError());
        } else {
            Check(!ran && hidden_value_executor.GetLastError().find("min_child_weight must be a number") !=
                              std::string::npos,
                  "a Min leaf weight below 0 is refused by the objective that reads it: " +
                      hidden_value_executor.GetLastError());
        }
    }

    const std::string missing_naive_bayes_target_json =
        R"({"nodes":[)"
        R"({"id":9603,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9604,"type":"NaiveBayesClassifier","name":"MissingTarget","parameters":{)"
        R"("feature_cols":"x,z"}})"
        R"(],"links":[{"start_node":9603,"end_node":9604}]})";

    cyxwiz::PipelineExecutor missing_naive_bayes_target_executor;
    Check(!missing_naive_bayes_target_executor.ExecutePipeline(
              missing_naive_bayes_target_json) &&
              missing_naive_bayes_target_executor.GetLastError().find(
                  "missing required parameter 'target_col'") != std::string::npos,
          "NaiveBayesClassifier missing target_col should fail validation: " +
              missing_naive_bayes_target_executor.GetLastError());

    const std::string bad_knn_metric_json =
        R"({"nodes":[)"
        R"({"id":9607,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9608,"type":"KNNClassifier","name":"BadMetric","parameters":{)"
        R"("target_col":"y","metric":"chebyshev"}})"
        R"(],"links":[{"start_node":9607,"end_node":9608}]})";

    cyxwiz::PipelineExecutor bad_knn_metric_executor;
    Check(!bad_knn_metric_executor.ExecutePipeline(bad_knn_metric_json) &&
              bad_knn_metric_executor.GetLastError().find("metric") != std::string::npos,
          "KNNClassifier unknown metric should fail validation: " +
              bad_knn_metric_executor.GetLastError());

    const std::string bad_logistic_c_json =
        R"({"nodes":[)"
        R"({"id":9611,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9612,"type":"LogisticRegressionNode","name":"BadC","parameters":{)"
        R"("target_col":"y","C":"0"}})"
        R"(],"links":[{"start_node":9611,"end_node":9612}]})";

    cyxwiz::PipelineExecutor bad_logistic_c_executor;
    Check(!bad_logistic_c_executor.ExecutePipeline(bad_logistic_c_json) &&
              bad_logistic_c_executor.GetLastError().find("C") != std::string::npos,
          "LogisticRegressionNode C = 0 should fail validation: " +
              bad_logistic_c_executor.GetLastError());

    const std::string bad_svm_kernel_json =
        R"({"nodes":[)"
        R"({"id":9615,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":9616,"type":"SVMClassifier","name":"BadKernel","parameters":{)"
        R"("target_col":"y","kernel":"laplacian"}})"
        R"(],"links":[{"start_node":9615,"end_node":9616}]})";

    cyxwiz::PipelineExecutor bad_svm_kernel_executor;
    Check(!bad_svm_kernel_executor.ExecutePipeline(bad_svm_kernel_json) &&
              bad_svm_kernel_executor.GetLastError().find("kernel") != std::string::npos,
          "SVMClassifier unknown kernel should fail validation: " +
              bad_svm_kernel_executor.GetLastError());

    const std::string missing_convolution_kernel_json =
        R"({"nodes":[)"
        R"({"id":316,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":317,"type":"Convolution1D","name":"MissingKernel","parameters":{)"
        R"("signal_col":"x"}})"
        R"(],"links":[{"start_node":316,"end_node":317}]})";

    cyxwiz::PipelineExecutor missing_convolution_kernel_executor;
    Check(!missing_convolution_kernel_executor.ExecutePipeline(
              missing_convolution_kernel_json),
          "Convolution1D missing kernel should fail validation");
    Check(missing_convolution_kernel_executor.GetLastError().find(
              "missing required parameter 'kernel'") != std::string::npos,
          "Convolution1D missing kernel validation should be specific: " +
              missing_convolution_kernel_executor.GetLastError());

    const std::string bad_convolution_kernel_json =
        R"({"nodes":[)"
        R"({"id":507,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":508,"type":"Convolution1D","name":"BadKernel","parameters":{)"
        R"("signal_col":"x","kernel":"0.25,oops,0.25"}})"
        R"(],"links":[{"start_node":507,"end_node":508}]})";

    cyxwiz::PipelineExecutor bad_convolution_kernel_executor;
    Check(!bad_convolution_kernel_executor.ExecutePipeline(
              bad_convolution_kernel_json),
          "Convolution1D malformed kernel should fail validation");
    Check(bad_convolution_kernel_executor.GetLastError().find(
              "Convolution1D kernel must be a comma-separated list of finite numbers") !=
              std::string::npos,
          "Convolution1D kernel validation should be specific: " +
              bad_convolution_kernel_executor.GetLastError());

    const std::string missing_label_encoder_column_json =
        R"({"nodes":[)"
        R"({"id":318,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":319,"type":"LabelEncoder","name":"MissingLabelColumn","parameters":{}})"
        R"(],"links":[{"start_node":318,"end_node":319}]})";

    cyxwiz::PipelineExecutor missing_label_encoder_column_executor;
    Check(!missing_label_encoder_column_executor.ExecutePipeline(
              missing_label_encoder_column_json),
          "LabelEncoder missing column should fail validation");
    Check(missing_label_encoder_column_executor.GetLastError().find(
              "missing required parameter 'column'") != std::string::npos,
          "LabelEncoder missing column validation should be specific: " +
              missing_label_encoder_column_executor.GetLastError());

    const std::string bad_count_vectorizer_norm_json =
        R"({"nodes":[)"
        R"({"id":320,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":321,"type":"CountVectorizer","name":"BadNorm","parameters":{)"
        R"("text_col":"phrase","norm":"cosine"}})"
        R"(],"links":[{"start_node":320,"end_node":321}]})";

    cyxwiz::PipelineExecutor bad_count_vectorizer_norm_executor;
    Check(!bad_count_vectorizer_norm_executor.ExecutePipeline(
              bad_count_vectorizer_norm_json),
          "CountVectorizer bad norm should fail validation");
    Check(bad_count_vectorizer_norm_executor.GetLastError().find(
              "CountVectorizer norm 'cosine' is not supported") !=
              std::string::npos,
          "CountVectorizer bad norm validation should be specific: " +
              bad_count_vectorizer_norm_executor.GetLastError());

    auto check_operator_field = [&registry](const std::string& dataset_id,
                                            const std::string& field_name,
                                            const std::string& message) {
        auto output = registry.GetArrowDataset(dataset_id);
        Check(output != nullptr, message + " output dataset is registered");
        auto table = output->GetArrowTable();
        Check(table != nullptr, message + " output table exists");
        Check(table->schema()->GetFieldIndex(field_name) >= 0,
              message + " output has " + field_name + " column");
    };

    const std::string uppercase_count_vectorizer_norm_json =
        R"({"nodes":[)"
        R"({"id":348,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":349,"type":"CountVectorizer","name":"CountVectorizer","parameters":{)"
        R"("text_col":"phrase","max_features":"2","norm":" NONE "}})"
        R"(],"links":[{"start_node":348,"end_node":349}]})";

    cyxwiz::PipelineExecutor uppercase_count_vectorizer_norm_executor;
    Check(uppercase_count_vectorizer_norm_executor.ExecutePipeline(
              uppercase_count_vectorizer_norm_json),
          "CountVectorizer uppercase norm should execute after normalization: " +
              uppercase_count_vectorizer_norm_executor.GetLastError());
    check_operator_field("ds_operator_CountVectorizer_349", "count_0",
                         "CountVectorizer uppercase norm");

    const std::string uppercase_tfidf_vectorizer_norm_json =
        R"({"nodes":[)"
        R"({"id":350,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":351,"type":"TFIDFVectorizer","name":"TFIDFVectorizer","parameters":{)"
        R"("text_col":"phrase","max_features":"2","norm":"L1"}})"
        R"(],"links":[{"start_node":350,"end_node":351}]})";

    cyxwiz::PipelineExecutor uppercase_tfidf_vectorizer_norm_executor;
    Check(uppercase_tfidf_vectorizer_norm_executor.ExecutePipeline(
              uppercase_tfidf_vectorizer_norm_json),
          "TFIDFVectorizer uppercase norm should execute after normalization: " +
              uppercase_tfidf_vectorizer_norm_executor.GetLastError());
    check_operator_field("ds_operator_TFIDFVectorizer_351", "tfidf_0",
                         "TFIDFVectorizer uppercase norm");

    const std::string uppercase_ordinal_categories_json =
        R"({"nodes":[)"
        R"({"id":356,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":357,"type":"OrdinalEncoder","name":"OrdinalEncoder","parameters":{)"
        R"("columns":"phrase","categories":" AUTO "}})"
        R"(],"links":[{"start_node":356,"end_node":357}]})";

    cyxwiz::PipelineExecutor uppercase_ordinal_categories_executor;
    Check(uppercase_ordinal_categories_executor.ExecutePipeline(
              uppercase_ordinal_categories_json),
          "OrdinalEncoder uppercase categories should execute after normalization: " +
              uppercase_ordinal_categories_executor.GetLastError());
    check_operator_field("ds_operator_OrdinalEncoder_357", "phrase",
                         "OrdinalEncoder uppercase categories");

    const std::string bad_ordinal_column_type_json =
        R"({"nodes":[)"
        R"({"id":358,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":359,"type":"OrdinalEncoder","name":"BadOrdinalColumn","parameters":{)"
        R"("columns":"x","categories":"auto"}})"
        R"(],"links":[{"start_node":358,"end_node":359}]})";

    cyxwiz::PipelineExecutor bad_ordinal_column_type_executor;
    Check(!bad_ordinal_column_type_executor.ExecutePipeline(
              bad_ordinal_column_type_json),
          "OrdinalEncoder numeric categorical columns should fail schema validation");
    Check(bad_ordinal_column_type_executor.GetLastError().find(
              "OrdinalEncoder: categorical column 'x' must be string/large_string") !=
              std::string::npos,
          "OrdinalEncoder columns validation should be specific: " +
              bad_ordinal_column_type_executor.GetLastError());

    const std::string sentiment_columns_json =
        R"({"nodes":[)"
        R"({"id":352,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":353,"type":"SentimentAnalyzer","name":"Sentiment","parameters":{)"
        R"("text_col":"phrase"}})"
        R"(],"links":[{"start_node":352,"end_node":353}]})";

    cyxwiz::PipelineExecutor sentiment_columns_executor;
    Check(sentiment_columns_executor.ExecutePipeline(sentiment_columns_json),
          "SentimentAnalyzer should score with VADER: " + sentiment_columns_executor.GetLastError());
    check_operator_field("ds_operator_SentimentAnalyzer_353", "phrase_compound",
                         "SentimentAnalyzer adds the VADER compound beside the columns");
    check_operator_field("ds_operator_SentimentAnalyzer_353", "phrase_sentiment",
                         "SentimentAnalyzer adds the sentiment label");
    check_operator_field("ds_operator_SentimentAnalyzer_353", "phrase",
                         "SentimentAnalyzer keeps the input's columns");

    const std::string bad_tokenizer_text_type_json =
        R"({"nodes":[)"
        R"({"id":391,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":392,"type":"TextTokenizer","name":"BadTokenizerText","parameters":{)"
        R"("text_col":"x","max_length":"4"}})"
        R"(],"links":[{"start_node":391,"end_node":392}]})";

    cyxwiz::PipelineExecutor bad_tokenizer_text_type_executor;
    Check(!bad_tokenizer_text_type_executor.ExecutePipeline(
              bad_tokenizer_text_type_json),
          "TextTokenizer numeric text_col should fail schema validation");
    Check(bad_tokenizer_text_type_executor.GetLastError().find(
              "TextTokenizer: text column 'x' must be string/large_string") !=
              std::string::npos,
          "TextTokenizer text_col type validation should be specific: " +
              bad_tokenizer_text_type_executor.GetLastError());

    const std::string bad_count_vectorizer_text_type_json =
        R"({"nodes":[)"
        R"({"id":393,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":394,"type":"CountVectorizer","name":"BadCountText","parameters":{)"
        R"("text_col":"x","max_features":"2"}})"
        R"(],"links":[{"start_node":393,"end_node":394}]})";

    cyxwiz::PipelineExecutor bad_count_vectorizer_text_type_executor;
    Check(!bad_count_vectorizer_text_type_executor.ExecutePipeline(
              bad_count_vectorizer_text_type_json),
          "CountVectorizer numeric text_col should fail schema validation");
    Check(bad_count_vectorizer_text_type_executor.GetLastError().find(
              "CountVectorizer: text column 'x' must be string/large_string") !=
              std::string::npos,
          "CountVectorizer text_col type validation should be specific: " +
              bad_count_vectorizer_text_type_executor.GetLastError());

    const std::string bad_tfidf_label_column_json =
        R"({"nodes":[)"
        R"({"id":395,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":396,"type":"TFIDFVectorizer","name":"BadTfidfLabel","parameters":{)"
        R"("text_col":"phrase","max_features":"2","label_col":"missing"}})"
        R"(],"links":[{"start_node":395,"end_node":396}]})";

    cyxwiz::PipelineExecutor bad_tfidf_label_column_executor;
    Check(!bad_tfidf_label_column_executor.ExecutePipeline(
              bad_tfidf_label_column_json),
          "TFIDFVectorizer missing label_col should fail schema validation");
    Check(bad_tfidf_label_column_executor.GetLastError().find(
              "TFIDFVectorizer: label column 'missing' not found") !=
              std::string::npos,
          "TFIDFVectorizer label_col validation should be specific: " +
              bad_tfidf_label_column_executor.GetLastError());

    const std::string bad_sentiment_text_type_json =
        R"({"nodes":[)"
        R"({"id":397,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":398,"type":"SentimentAnalyzer","name":"BadSentimentText","parameters":{)"
        R"("text_col":"x"}})"
        R"(],"links":[{"start_node":397,"end_node":398}]})";

    cyxwiz::PipelineExecutor bad_sentiment_text_type_executor;
    Check(!bad_sentiment_text_type_executor.ExecutePipeline(
              bad_sentiment_text_type_json),
          "SentimentAnalyzer numeric text_col should fail schema validation");
    Check(bad_sentiment_text_type_executor.GetLastError().find(
              "SentimentAnalyzer: text column 'x' must be string/large_string") !=
              std::string::npos,
          "SentimentAnalyzer text_col type validation should be specific: " +
              bad_sentiment_text_type_executor.GetLastError());

    const std::string bad_kmeans_init_json =
        R"({"nodes":[)"
        R"({"id":322,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":323,"type":"KMeansCluster","name":"BadInit","parameters":{)"
        R"("init":"forgy"}})"
        R"(],"links":[{"start_node":322,"end_node":323}]})";

    cyxwiz::PipelineExecutor bad_kmeans_init_executor;
    Check(!bad_kmeans_init_executor.ExecutePipeline(bad_kmeans_init_json),
          "KMeansCluster bad init should fail validation");
    Check(bad_kmeans_init_executor.GetLastError().find(
              "KMeansCluster init 'forgy' is not supported") !=
              std::string::npos,
          "KMeansCluster bad init validation should be specific: " +
              bad_kmeans_init_executor.GetLastError());

    auto check_cluster_output = [&registry](const std::string& dataset_id,
                                            const std::string& message) {
        auto output = registry.GetArrowDataset(dataset_id);
        Check(output != nullptr, message + " output dataset is registered");
        auto table = output->GetArrowTable();
        Check(table != nullptr, message + " output table exists");
        Check(table->schema()->GetFieldIndex("cluster_id") >= 0,
              message + " output has cluster_id column");
    };

    const std::string uppercase_kmeans_init_json =
        R"({"nodes":[)"
        R"({"id":340,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":341,"type":"KMeansCluster","name":"KMeans","parameters":{)"
        R"("feature_cols":"x,y","n_clusters":"2","max_iter":"10","n_init":"1","init":" RANDOM "}})"
        R"(],"links":[{"start_node":340,"end_node":341}]})";

    cyxwiz::PipelineExecutor uppercase_kmeans_init_executor;
    Check(uppercase_kmeans_init_executor.ExecutePipeline(uppercase_kmeans_init_json),
          "KMeansCluster uppercase init should execute after normalization: " +
              uppercase_kmeans_init_executor.GetLastError());
    check_cluster_output("ds_operator_KMeansCluster_341", "KMeansCluster uppercase init");

    const std::string bad_kmeans_label_col_json =
        R"({"nodes":[)"
        R"({"id":415,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":416,"type":"KMeansCluster","name":"BadKMeansLabel","parameters":{)"
        R"("label_col":"missing","n_clusters":"2","max_iter":"10","n_init":"1"}})"
        R"(],"links":[{"start_node":415,"end_node":416}]})";

    cyxwiz::PipelineExecutor bad_kmeans_label_col_executor;
    Check(!bad_kmeans_label_col_executor.ExecutePipeline(
              bad_kmeans_label_col_json),
          "KMeansCluster missing label_col should fail schema validation");
    Check(bad_kmeans_label_col_executor.GetLastError().find(
              "KMeansCluster: label column 'missing' not found") !=
              std::string::npos,
          "KMeansCluster label_col validation should be specific: " +
              bad_kmeans_label_col_executor.GetLastError());

    const std::string bad_dbscan_eps_json =
        R"({"nodes":[)"
        R"({"id":377,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":378,"type":"DBSCANCluster","name":"BadDBSCANEps","parameters":{)"
        R"("feature_cols":"x,y","eps":"0","min_samples":"1"}})"
        R"(],"links":[{"start_node":377,"end_node":378}]})";

    cyxwiz::PipelineExecutor bad_dbscan_eps_executor;
    Check(!bad_dbscan_eps_executor.ExecutePipeline(bad_dbscan_eps_json),
          "DBSCANCluster zero eps should fail validation");
    Check(bad_dbscan_eps_executor.GetLastError().find(
              "DBSCANCluster eps must be a number greater than") !=
              std::string::npos,
          "DBSCANCluster eps validation should be specific: " +
              bad_dbscan_eps_executor.GetLastError());

    const std::string uppercase_dbscan_metric_json =
        R"({"nodes":[)"
        R"({"id":342,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":343,"type":"DBSCANCluster","name":"DBSCAN","parameters":{)"
        R"("feature_cols":"x,y","eps":"50","min_samples":"1","metric":"MANHATTAN"}})"
        R"(],"links":[{"start_node":342,"end_node":343}]})";

    cyxwiz::PipelineExecutor uppercase_dbscan_metric_executor;
    Check(uppercase_dbscan_metric_executor.ExecutePipeline(
              uppercase_dbscan_metric_json),
          "DBSCANCluster uppercase metric should execute after normalization: " +
              uppercase_dbscan_metric_executor.GetLastError());
    check_cluster_output("ds_operator_DBSCANCluster_343", "DBSCANCluster uppercase metric");

    const std::string uppercase_hierarchical_choices_json =
        R"({"nodes":[)"
        R"({"id":344,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":345,"type":"HierarchicalCluster","name":"Hierarchical","parameters":{)"
        R"("feature_cols":"x,y","n_clusters":"2","linkage":" COMPLETE ","metric":"COSINE"}})"
        R"(],"links":[{"start_node":344,"end_node":345}]})";

    cyxwiz::PipelineExecutor uppercase_hierarchical_choices_executor;
    Check(uppercase_hierarchical_choices_executor.ExecutePipeline(
              uppercase_hierarchical_choices_json),
          "HierarchicalCluster uppercase choices should execute after normalization: " +
              uppercase_hierarchical_choices_executor.GetLastError());
    check_cluster_output("ds_operator_HierarchicalCluster_345",
                         "HierarchicalCluster uppercase choices");

    const std::string bad_hierarchical_ward_metric_json =
        R"({"nodes":[)"
        R"({"id":362,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":363,"type":"HierarchicalCluster","name":"BadHierarchicalWardMetric","parameters":{)"
        R"("feature_cols":"x,y","n_clusters":"2","linkage":" WARD ","metric":"COSINE"}})"
        R"(],"links":[{"start_node":362,"end_node":363}]})";

    cyxwiz::PipelineExecutor bad_hierarchical_ward_metric_executor;
    Check(!bad_hierarchical_ward_metric_executor.ExecutePipeline(
              bad_hierarchical_ward_metric_json),
          "HierarchicalCluster ward with non-euclidean metric should fail validation");
    Check(bad_hierarchical_ward_metric_executor.GetLastError().find(
              "HierarchicalCluster linkage='ward' requires metric='euclidean'") !=
              std::string::npos,
          "HierarchicalCluster ward metric validation should be central and specific: " +
              bad_hierarchical_ward_metric_executor.GetLastError());

    const std::string uppercase_gmm_covariance_json =
        R"({"nodes":[)"
        R"({"id":346,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":347,"type":"GMMCluster","name":"GMM","parameters":{)"
        R"("feature_cols":"x,y","n_components":"1","max_iter":"10","n_init":"1","covariance_type":"DIAG"}})"
        R"(],"links":[{"start_node":346,"end_node":347}]})";

    cyxwiz::PipelineExecutor uppercase_gmm_covariance_executor;
    Check(uppercase_gmm_covariance_executor.ExecutePipeline(
              uppercase_gmm_covariance_json),
          "GMMCluster uppercase covariance_type should execute after normalization: " +
              uppercase_gmm_covariance_executor.GetLastError());
    check_cluster_output("ds_operator_GMMCluster_347", "GMMCluster uppercase covariance_type");

    const std::string bad_gmm_feature_type_json =
        R"({"nodes":[)"
        R"({"id":705,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":706,"type":"GMMCluster","name":"BadGMMFeature","parameters":{)"
        R"("feature_cols":"phrase","n_components":"1","max_iter":"10","n_init":"1"}})"
        R"(],"links":[{"start_node":705,"end_node":706}]})";

    cyxwiz::PipelineExecutor bad_gmm_feature_type_executor;
    Check(!bad_gmm_feature_type_executor.ExecutePipeline(bad_gmm_feature_type_json),
          "GMMCluster string feature_cols should fail schema validation");
    Check(bad_gmm_feature_type_executor.GetLastError().find(
              "GMMCluster: feature column 'phrase' must be numeric") !=
              std::string::npos,
          "GMMCluster feature_cols validation should be specific: " +
              bad_gmm_feature_type_executor.GetLastError());

    // t-SNE and UMAP (TOFIX129 D5): numeric features only; a run adds the embedding beside the input.
    for (const char* type : {"TSNENode", "UMAPNode"}) {
        const std::string bad_embedding_json =
            R"({"nodes":[)"
            R"({"id":707,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":708,"type":")" + std::string(type) + R"(","name":"BadEmbedding","parameters":{)"
            R"("feature_cols":"phrase"}})"
            R"(],"links":[{"start_node":707,"end_node":708}]})";
        cyxwiz::PipelineExecutor bad_embedding_executor;
        Check(!bad_embedding_executor.ExecutePipeline(bad_embedding_json),
              std::string(type) + " string feature_cols should fail schema validation");
        Check(bad_embedding_executor.GetLastError().find("feature column 'phrase' must be numeric") != std::string::npos,
              std::string(type) + " feature_cols validation should be specific: " + bad_embedding_executor.GetLastError());

        const std::string embedding_json =
            R"({"nodes":[)"
            R"({"id":709,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":710,"type":")" + std::string(type) + R"(","name":"Embedding","parameters":{)"
            R"("feature_cols":"x,y","perplexity":"2","iterations":"250","n_neighbors":"3"}})"
            R"(],"links":[{"start_node":709,"end_node":710}]})";
        cyxwiz::PipelineExecutor embedding_executor;
        Check(embedding_executor.ExecutePipeline(embedding_json),
              std::string(type) + " should run as an operator: " + embedding_executor.GetLastError());
        const auto embedded_dataset = registry.GetArrowDataset("ds_operator_" + std::string(type) + "_710");
        const auto embedded = embedded_dataset ? embedded_dataset->GetArrowTable() : nullptr;
        const std::string prefix = std::string(type) == "TSNENode" ? "tsne_" : "umap_";
        Check(embedded && embedded->GetColumnByName(prefix + "0") && embedded->GetColumnByName(prefix + "1") && embedded->GetColumnByName("x"),
              std::string(type) + " should add its embedding beside the input columns");
    }

    const std::string bad_exp_smoothing_method_json =
        R"({"nodes":[)"
        R"({"id":324,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":325,"type":"ExponentialSmoothing","name":"BadSmoothingMethod","parameters":{)"
        R"("signal_col":"signal","method":"ets"}})"
        R"(],"links":[{"start_node":324,"end_node":325}]})";

    cyxwiz::PipelineExecutor bad_exp_smoothing_method_executor;
    Check(!bad_exp_smoothing_method_executor.ExecutePipeline(
              bad_exp_smoothing_method_json),
          "ExponentialSmoothing bad method should fail validation");
    Check(bad_exp_smoothing_method_executor.GetLastError().find(
              "ExponentialSmoothing method 'ets' is not supported") !=
              std::string::npos,
          "ExponentialSmoothing bad method validation should be specific: " +
              bad_exp_smoothing_method_executor.GetLastError());

    const std::string bad_filter_sample_rate_json =
        R"({"nodes":[)"
        R"({"id":379,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":380,"type":"FilterDesigner","name":"BadFilterSampleRate","parameters":{)"
        R"("signal_col":"signal","cutoff":"0.1","sample_rate":"0","order":"2"}})"
        R"(],"links":[{"start_node":379,"end_node":380}]})";

    cyxwiz::PipelineExecutor bad_filter_sample_rate_executor;
    Check(!bad_filter_sample_rate_executor.ExecutePipeline(
              bad_filter_sample_rate_json),
          "FilterDesigner zero sample_rate should fail validation");
    Check(bad_filter_sample_rate_executor.GetLastError().find(
              "FilterDesigner sample_rate must be a number greater than") !=
              std::string::npos,
          "FilterDesigner sample_rate validation should be specific: " +
              bad_filter_sample_rate_executor.GetLastError());

    const std::string bad_filter_cutoff_high_json =
        R"({"nodes":[)"
        R"({"id":509,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":510,"type":"FilterDesigner","name":"BadFilterCutoffHigh","parameters":{)"
        R"("signal_col":"signal","filter_type":"bandpass","cutoff":"0.4","cutoff_high":"0.2","sample_rate":"1","order":"2"}})"
        R"(],"links":[{"start_node":509,"end_node":510}]})";

    cyxwiz::PipelineExecutor bad_filter_cutoff_high_executor;
    Check(!bad_filter_cutoff_high_executor.ExecutePipeline(
              bad_filter_cutoff_high_json),
          "FilterDesigner inverted band cutoff should fail validation");
    Check(bad_filter_cutoff_high_executor.GetLastError().find(
              "FilterDesigner bandpass requires cutoff_high > cutoff") !=
              std::string::npos,
          "FilterDesigner band cutoff validation should be specific: " +
              bad_filter_cutoff_high_executor.GetLastError());

    const std::string missing_filter_cutoff_high_json =
        R"({"nodes":[)"
        R"({"id":511,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":512,"type":"FilterDesigner","name":"MissingFilterCutoffHigh","parameters":{)"
        R"("signal_col":"signal","filter_type":"bandstop","cutoff":"0.4","sample_rate":"1","order":"2"}})"
        R"(],"links":[{"start_node":511,"end_node":512}]})";

    cyxwiz::PipelineExecutor missing_filter_cutoff_high_executor;
    Check(!missing_filter_cutoff_high_executor.ExecutePipeline(
              missing_filter_cutoff_high_json),
          "FilterDesigner band filter without cutoff_high should fail validation");
    Check(missing_filter_cutoff_high_executor.GetLastError().find(
              "FilterDesigner bandstop requires cutoff_high") !=
              std::string::npos,
          "FilterDesigner missing cutoff_high validation should be specific: " +
              missing_filter_cutoff_high_executor.GetLastError());

    const std::string bad_fft_sample_rate_json =
        R"({"nodes":[)"
        R"({"id":385,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":386,"type":"FFTNode","name":"BadFFTSampleRate","parameters":{)"
        R"("signal_col":"signal","sample_rate":"0"}})"
        R"(],"links":[{"start_node":385,"end_node":386}]})";

    cyxwiz::PipelineExecutor bad_fft_sample_rate_executor;
    Check(!bad_fft_sample_rate_executor.ExecutePipeline(
              bad_fft_sample_rate_json),
          "FFTNode zero sample_rate should fail validation");
    Check(bad_fft_sample_rate_executor.GetLastError().find(
              "FFTNode sample_rate must be a number greater than") !=
              std::string::npos,
          "FFTNode sample_rate validation should be specific: " +
              bad_fft_sample_rate_executor.GetLastError());

    const std::string bad_fft_signal_type_json =
        R"({"nodes":[)"
        R"({"id":399,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":400,"type":"FFTNode","name":"BadFFTSignal","parameters":{)"
        R"("signal_col":"phrase","sample_rate":"1"}})"
        R"(],"links":[{"start_node":399,"end_node":400}]})";

    cyxwiz::PipelineExecutor bad_fft_signal_type_executor;
    Check(!bad_fft_signal_type_executor.ExecutePipeline(
              bad_fft_signal_type_json),
          "FFTNode string signal_col should fail schema validation");
    Check(bad_fft_signal_type_executor.GetLastError().find(
              "FFTNode: signal column 'phrase' must be numeric") !=
              std::string::npos,
          "FFTNode signal_col validation should be specific: " +
              bad_fft_signal_type_executor.GetLastError());

    const std::string uppercase_filter_type_json =
        R"({"nodes":[)"
        R"({"id":354,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":355,"type":"FilterDesigner","name":"Filter","parameters":{)"
        R"("signal_col":"signal","filter_type":" HIGHPASS ","cutoff":"0.1","sample_rate":"1.0","order":"2"}})"
        R"(],"links":[{"start_node":354,"end_node":355}]})";

    cyxwiz::PipelineExecutor uppercase_filter_type_executor;
    Check(uppercase_filter_type_executor.ExecutePipeline(uppercase_filter_type_json),
          "FilterDesigner uppercase filter_type should execute after normalization: " +
              uppercase_filter_type_executor.GetLastError());
    check_operator_field("ds_operator_FilterDesigner_355", "signal",
                         "FilterDesigner uppercase filter_type");
    check_operator_field("ds_operator_FilterDesigner_355", "signal_filtered",
                         "FilterDesigner adds the filtered column beside the signal");

    // The signal nodes' column contracts (TOFIX129 D7): a one-sided spectrum
    // table, a filtered column beside the input's, the wavelet parts, and
    // the FFT table back to the 32 samples.
    const auto rows_of = [&registry](const std::string& dataset_id) {
        auto output = registry.GetArrowDataset(dataset_id);
        return output && output->GetArrowTable() ? output->GetArrowTable()->num_rows() : int64_t{-1};
    };
    const std::string signal_input_json =
        R"({"id":360,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)";
    const std::string fft_chain_json =
        R"({"nodes":[)" + signal_input_json +
        R"({"id":361,"type":"FFTNode","name":"Spectrum","parameters":{"signal_col":"signal","sample_rate":"10"}},)"
        R"({"id":362,"type":"IFFTNode","name":"Back","parameters":{"samples":"32"}})"
        R"(],"links":[{"start_node":360,"end_node":361},{"start_node":361,"end_node":362}]})";
    cyxwiz::PipelineExecutor fft_chain_executor;
    Check(fft_chain_executor.ExecutePipeline(fft_chain_json),
          "FFT then IFFT should execute: " + fft_chain_executor.GetLastError());
    for (const char* column : {"frequency", "period", "amplitude", "phase", "power_density", "real", "imag"})
        check_operator_field("ds_operator_FFTNode_361", column, "FFT spectrum table");
    Check(rows_of("ds_operator_FFTNode_361") == 17, "FFT: 32 samples give 17 one-sided bins");
    check_operator_field("ds_operator_IFFTNode_362", "signal", "IFFT signal table");
    Check(rows_of("ds_operator_IFFTNode_362") == 32, "IFFT: the 32 samples come back");

    const std::string convolution_json =
        R"({"nodes":[)" + signal_input_json +
        R"({"id":363,"type":"Convolution1D","name":"Smooth","parameters":{"signal_col":"signal","kernel":"0.25,0.5,0.25"}})"
        R"(],"links":[{"start_node":360,"end_node":363}]})";
    cyxwiz::PipelineExecutor convolution_executor;
    Check(convolution_executor.ExecutePipeline(convolution_json),
          "Convolution1D should execute: " + convolution_executor.GetLastError());
    check_operator_field("ds_operator_Convolution1D_363", "signal", "Convolution1D keeps the signal");
    check_operator_field("ds_operator_Convolution1D_363", "signal_filtered", "Convolution1D adds the filtered column");
    Check(rows_of("ds_operator_Convolution1D_363") == 32, "Convolution1D keeps the rows");

    const std::string wavelet_json =
        R"({"nodes":[)" + signal_input_json +
        R"({"id":364,"type":"WaveletTransform","name":"Parts","parameters":{"signal_col":"signal","wavelet":"db2","level":"2","denoise":"soft"}})"
        R"(],"links":[{"start_node":360,"end_node":364}]})";
    cyxwiz::PipelineExecutor wavelet_executor;
    Check(wavelet_executor.ExecutePipeline(wavelet_json),
          "WaveletTransform should execute: " + wavelet_executor.GetLastError());
    for (const char* column : {"signal", "signal_A2", "signal_D2", "signal_D1", "signal_denoised"})
        check_operator_field("ds_operator_WaveletTransform_364", column, "WaveletTransform parts");
    Check(rows_of("ds_operator_WaveletTransform_364") == 32, "WaveletTransform keeps the rows");

    const std::string default_filter_json =
        R"({"nodes":[)" + signal_input_json +
        R"({"id":365,"type":"FilterDesigner","name":"Defaults","parameters":{"signal_col":"signal"}})"
        R"(],"links":[{"start_node":360,"end_node":365}]})";
    cyxwiz::PipelineExecutor default_filter_executor;
    Check(default_filter_executor.ExecutePipeline(default_filter_json),
          "FilterDesigner runs with its defaults (cutoff 0.1 at fs 1, 31 taps): " + default_filter_executor.GetLastError());
    check_operator_field("ds_operator_FilterDesigner_365", "signal_filtered", "FilterDesigner defaults");

    const std::string uppercase_decomposition_choices_json =
        R"({"nodes":[)"
        R"({"id":356,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":357,"type":"TimeSeriesDecomposition","name":"Decompose","parameters":{)"
        R"("signal_col":"signal","period":"4","method":" MULTIPLICATIVE ","algorithm":"CLASSICAL"}})"
        R"(],"links":[{"start_node":356,"end_node":357}]})";

    cyxwiz::PipelineExecutor uppercase_decomposition_choices_executor;
    Check(uppercase_decomposition_choices_executor.ExecutePipeline(
              uppercase_decomposition_choices_json),
          "TimeSeriesDecomposition uppercase choices should execute after normalization: " +
              uppercase_decomposition_choices_executor.GetLastError());
    check_operator_field("ds_operator_TimeSeriesDecomposition_357", "trend",
                         "TimeSeriesDecomposition uppercase choices");

    const std::string bad_decomposition_signal_type_json =
        R"({"nodes":[)"
        R"({"id":401,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":402,"type":"TimeSeriesDecomposition","name":"BadDecomposeSignal","parameters":{)"
        R"("signal_col":"phrase","period":"2"}})"
        R"(],"links":[{"start_node":401,"end_node":402}]})";

    cyxwiz::PipelineExecutor bad_decomposition_signal_type_executor;
    Check(!bad_decomposition_signal_type_executor.ExecutePipeline(
              bad_decomposition_signal_type_json),
          "TimeSeriesDecomposition string signal_col should fail schema validation");
    Check(bad_decomposition_signal_type_executor.GetLastError().find(
              "TimeSeriesDecomposition: signal column 'phrase' must be numeric") !=
              std::string::npos,
          "TimeSeriesDecomposition signal_col validation should be specific: " +
              bad_decomposition_signal_type_executor.GetLastError());

    const std::string bad_stationarity_max_lags_json =
        R"({"nodes":[)"
        R"({"id":387,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":388,"type":"StationarityTest","name":"BadStationarityMaxLags","parameters":{)"
        R"("signal_col":"signal","max_lags":"-2"}})"
        R"(],"links":[{"start_node":387,"end_node":388}]})";

    cyxwiz::PipelineExecutor bad_stationarity_max_lags_executor;
    Check(!bad_stationarity_max_lags_executor.ExecutePipeline(
              bad_stationarity_max_lags_json),
          "StationarityTest max_lags below sentinel should fail validation");
    Check(bad_stationarity_max_lags_executor.GetLastError().find(
              "StationarityTest max_lags must be an integer >= -1") !=
              std::string::npos,
          "StationarityTest max_lags validation should be specific: " +
              bad_stationarity_max_lags_executor.GetLastError());

    const std::string bad_seasonality_min_period_json =
        R"({"nodes":[)"
        R"({"id":389,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":390,"type":"SeasonalityDetector","name":"BadSeasonalityMinPeriod","parameters":{)"
        R"("signal_col":"signal","min_period":"1"}})"
        R"(],"links":[{"start_node":389,"end_node":390}]})";

    cyxwiz::PipelineExecutor bad_seasonality_min_period_executor;
    Check(!bad_seasonality_min_period_executor.ExecutePipeline(
              bad_seasonality_min_period_json),
          "SeasonalityDetector min_period below 2 should fail validation");
    Check(bad_seasonality_min_period_executor.GetLastError().find(
              "SeasonalityDetector min_period must be an integer >= 2") !=
              std::string::npos,
          "SeasonalityDetector min_period validation should be specific: " +
              bad_seasonality_min_period_executor.GetLastError());

    const std::string uppercase_exp_smoothing_method_json =
        R"({"nodes":[)"
        R"({"id":358,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(ts_analysis_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":359,"type":"ExponentialSmoothing","name":"Smoothing","parameters":{)"
        R"("signal_col":"signal","method":" HOLT "}})"
        R"(],"links":[{"start_node":358,"end_node":359}]})";

    cyxwiz::PipelineExecutor uppercase_exp_smoothing_method_executor;
    Check(uppercase_exp_smoothing_method_executor.ExecutePipeline(
              uppercase_exp_smoothing_method_json),
          "ExponentialSmoothing uppercase method should execute after normalization: " +
              uppercase_exp_smoothing_method_executor.GetLastError());
    check_operator_field("ds_operator_ExponentialSmoothing_359", "fitted",
                         "ExponentialSmoothing uppercase method");

    const std::string bad_time_series_features_value_type_json =
        R"({"nodes":[)"
        R"({"id":403,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":404,"type":"TimeSeriesFeatures","name":"BadTSFeaturesValue","parameters":{)"
        R"("value_col":"phrase","lag_values":"1","rolling_windows":"2"}})"
        R"(],"links":[{"start_node":403,"end_node":404}]})";

    cyxwiz::PipelineExecutor bad_time_series_features_value_type_executor;
    Check(!bad_time_series_features_value_type_executor.ExecutePipeline(
              bad_time_series_features_value_type_json),
          "TimeSeriesFeatures string value_col should fail schema validation");
    Check(bad_time_series_features_value_type_executor.GetLastError().find(
              "TimeSeriesFeatures: value column 'phrase' must be numeric") !=
              std::string::npos,
          "TimeSeriesFeatures value_col validation should be specific: " +
              bad_time_series_features_value_type_executor.GetLastError());

    const std::string bad_log_transform_value_type_json =
        R"({"nodes":[)"
        R"({"id":707,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":708,"type":"LogTransform","name":"BadLogValue","parameters":{)"
        R"("columns":"phrase"}})"
        R"(],"links":[{"start_node":707,"end_node":708}]})";

    cyxwiz::PipelineExecutor bad_log_transform_value_type_executor;
    Check(!bad_log_transform_value_type_executor.ExecutePipeline(
              bad_log_transform_value_type_json),
          "LogTransform string columns should fail schema validation");
    Check(bad_log_transform_value_type_executor.GetLastError().find(
              "LogTransform: column 'phrase' must be numeric") !=
              std::string::npos,
          "LogTransform columns validation should be specific: " +
              bad_log_transform_value_type_executor.GetLastError());

    const std::string bad_differencing_value_type_json =
        R"({"nodes":[)"
        R"({"id":709,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":710,"type":"Differencing","name":"BadDifferencingValue","parameters":{)"
        R"("value_col":"phrase","lag":"1","order":"1"}})"
        R"(],"links":[{"start_node":709,"end_node":710}]})";

    cyxwiz::PipelineExecutor bad_differencing_value_type_executor;
    Check(!bad_differencing_value_type_executor.ExecutePipeline(
              bad_differencing_value_type_json),
          "Differencing string value_col should fail schema validation");
    Check(bad_differencing_value_type_executor.GetLastError().find(
              "Differencing: value column 'phrase' must be numeric") !=
              std::string::npos,
          "Differencing value_col validation should be specific: " +
              bad_differencing_value_type_executor.GetLastError());

    const std::string bad_arima_signal_type_json =
        R"({"nodes":[)"
        R"({"id":711,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":712,"type":"ARIMAForecaster","name":"BadARIMASignal","parameters":{)"
        R"("signal_col":"phrase"}})"
        R"(],"links":[{"start_node":711,"end_node":712}]})";

    cyxwiz::PipelineExecutor bad_arima_signal_type_executor;
    Check(!bad_arima_signal_type_executor.ExecutePipeline(
              bad_arima_signal_type_json),
          "ARIMAForecaster string signal_col should fail schema validation");
    Check(bad_arima_signal_type_executor.GetLastError().find(
              "ARIMAForecaster: signal column 'phrase' must be numeric") !=
              std::string::npos,
          "ARIMAForecaster signal_col validation should be specific: " +
              bad_arima_signal_type_executor.GetLastError());

    const std::string missing_decomposition_period_json =
        R"({"nodes":[)"
        R"({"id":326,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":327,"type":"TimeSeriesDecomposition","name":"MissingPeriod","parameters":{)"
        R"("signal_col":"signal"}})"
        R"(],"links":[{"start_node":326,"end_node":327}]})";

    cyxwiz::PipelineExecutor missing_decomposition_period_executor;
    Check(!missing_decomposition_period_executor.ExecutePipeline(
              missing_decomposition_period_json),
          "TimeSeriesDecomposition missing period should fail validation");
    Check(missing_decomposition_period_executor.GetLastError().find(
              "missing required parameter 'period'") != std::string::npos,
          "TimeSeriesDecomposition missing period validation should be specific: " +
              missing_decomposition_period_executor.GetLastError());

    const std::string bad_ts_window_input_width_json =
        R"({"nodes":[)"
        R"({"id":328,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":329,"type":"TimeSeriesWindow","name":"BadInputWidth","parameters":{)"
        R"("value_col":"value","input_width":"0"}})"
        R"(],"links":[{"start_node":328,"end_node":329}]})";

    cyxwiz::PipelineExecutor bad_ts_window_input_width_executor;
    Check(!bad_ts_window_input_width_executor.ExecutePipeline(
              bad_ts_window_input_width_json),
          "TimeSeriesWindow input_width 0 should fail validation");
    Check(bad_ts_window_input_width_executor.GetLastError().find(
              "TimeSeriesWindow input_width must be an integer >= 1") !=
              std::string::npos,
          "TimeSeriesWindow input_width validation should be specific: " +
              bad_ts_window_input_width_executor.GetLastError());

    const std::string bad_ts_segment_threshold_json =
        R"({"nodes":[)"
        R"({"id":423,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":424,"type":"TimeSeriesSegment","name":"BadGap","parameters":{)"
        R"("timestamp_col":"value","gap_threshold_seconds":"0"}})"
        R"(],"links":[{"start_node":423,"end_node":424}]})";
    cyxwiz::PipelineExecutor bad_ts_segment_threshold_executor;
    Check(!bad_ts_segment_threshold_executor.ExecutePipeline(
              bad_ts_segment_threshold_json),
          "TimeSeriesSegment zero threshold should fail validation");
    Check(bad_ts_segment_threshold_executor.GetLastError().find(
              "TimeSeriesSegment gap_threshold_seconds must be a number "
              "greater than") !=
              std::string::npos,
          "TimeSeriesSegment threshold validation should be specific: " +
              bad_ts_segment_threshold_executor.GetLastError());

    const std::string bad_ts_window_feature_type_json =
        R"({"nodes":[)"
        R"({"id":417,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":418,"type":"TimeSeriesWindow","name":"BadWindowFeature","parameters":{)"
        R"("value_col":"x","feature_cols":"phrase","input_width":"1","shift":"1"}})"
        R"(],"links":[{"start_node":417,"end_node":418}]})";

    cyxwiz::PipelineExecutor bad_ts_window_feature_type_executor;
    Check(!bad_ts_window_feature_type_executor.ExecutePipeline(
              bad_ts_window_feature_type_json),
          "TimeSeriesWindow string feature_cols should fail schema validation");
    Check(bad_ts_window_feature_type_executor.GetLastError().find(
              "TimeSeriesWindow: feature column 'phrase' must be numeric") !=
              std::string::npos,
          "TimeSeriesWindow feature_cols validation should be specific: " +
              bad_ts_window_feature_type_executor.GetLastError());

    const std::string bad_ts_window_time_type_json =
        R"({"nodes":[)"
        R"({"id":419,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":420,"type":"TimeSeriesWindow","name":"BadWindowTime","parameters":{)"
        R"("value_col":"x","time_col":"phrase","input_width":"1","shift":"1"}})"
        R"(],"links":[{"start_node":419,"end_node":420}]})";

    cyxwiz::PipelineExecutor bad_ts_window_time_type_executor;
    Check(!bad_ts_window_time_type_executor.ExecutePipeline(
              bad_ts_window_time_type_json),
          "TimeSeriesWindow string time_col should fail schema validation");
    Check(bad_ts_window_time_type_executor.GetLastError().find(
              "TimeSeriesWindow: time column 'phrase' must be numeric") !=
              std::string::npos,
          "TimeSeriesWindow time_col validation should be specific: " +
              bad_ts_window_time_type_executor.GetLastError());

    const std::string ts_window_multivariate_time_json =
        R"({"nodes":[)"
        R"({"id":421,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(mixed_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":422,"type":"TimeSeriesWindow","name":"WindowMultiTime","parameters":{)"
        R"("value_col":"x","feature_cols":"y","time_col":"x","input_width":"1","shift":"1"}})"
        R"(],"links":[{"start_node":421,"end_node":422}]})";

    cyxwiz::PipelineExecutor ts_window_multivariate_time_executor;
    Check(ts_window_multivariate_time_executor.ExecutePipeline(
              ts_window_multivariate_time_json),
          "TimeSeriesWindow numeric feature_cols/time_col should execute: " +
              ts_window_multivariate_time_executor.GetLastError());
    auto ts_window_multi = registry.GetArrowDataset("ds_operator_TimeSeriesWindow_422");
    Check(ts_window_multi != nullptr,
          "TimeSeriesWindow multivariate/time output dataset is registered");
    auto ts_window_multi_table = ts_window_multi->GetArrowTable();
    Check(ts_window_multi_table != nullptr,
          "TimeSeriesWindow multivariate/time output table exists");
    Check(ts_window_multi_table->schema()->GetFieldIndex("y_x_0") >= 0,
          "TimeSeriesWindow multivariate output has feature block");
    Check(ts_window_multi_table->schema()->GetFieldIndex("__window_start_time") >= 0,
          "TimeSeriesWindow multivariate output has time metadata");

    const std::string bad_ts_features_lags_json =
        R"({"nodes":[)"
        R"({"id":330,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":331,"type":"TimeSeriesFeatures","name":"BadLags","parameters":{)"
        R"("value_col":"value","lag_values":"1,0"}})"
        R"(],"links":[{"start_node":330,"end_node":331}]})";

    cyxwiz::PipelineExecutor bad_ts_features_lags_executor;
    Check(!bad_ts_features_lags_executor.ExecutePipeline(
              bad_ts_features_lags_json),
          "TimeSeriesFeatures lag_values containing 0 should fail validation");
    Check(bad_ts_features_lags_executor.GetLastError().find(
              "TimeSeriesFeatures lag_values must be a comma-separated list of integers >= 1") !=
              std::string::npos,
          "TimeSeriesFeatures lag_values validation should be specific: " +
              bad_ts_features_lags_executor.GetLastError());

    const std::string bad_pca_components_json =
        R"({"nodes":[)"
        R"({"id":332,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":333,"type":"PCANode","name":"BadComponents","parameters":{)"
        R"("n_components":"0"}})"
        R"(],"links":[{"start_node":332,"end_node":333}]})";

    cyxwiz::PipelineExecutor bad_pca_components_executor;
    Check(!bad_pca_components_executor.ExecutePipeline(bad_pca_components_json),
          "PCANode n_components 0 should fail validation");
    Check(bad_pca_components_executor.GetLastError().find(
              "PCANode n_components must be an integer >= 1") !=
              std::string::npos,
          "PCANode n_components validation should be specific: " +
              bad_pca_components_executor.GetLastError());

    const std::string bad_kmeans_max_iter_json =
        R"({"nodes":[)"
        R"({"id":334,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":335,"type":"KMeansCluster","name":"BadMaxIter","parameters":{)"
        R"("max_iter":"0"}})"
        R"(],"links":[{"start_node":334,"end_node":335}]})";

    cyxwiz::PipelineExecutor bad_kmeans_max_iter_executor;
    Check(!bad_kmeans_max_iter_executor.ExecutePipeline(bad_kmeans_max_iter_json),
          "KMeansCluster max_iter 0 should fail validation");
    Check(bad_kmeans_max_iter_executor.GetLastError().find(
              "KMeansCluster max_iter must be an integer >= 1") !=
              std::string::npos,
          "KMeansCluster max_iter validation should be specific: " +
              bad_kmeans_max_iter_executor.GetLastError());

    const std::string bad_decomposition_period_json =
        R"({"nodes":[)"
        R"({"id":336,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":337,"type":"TimeSeriesDecomposition","name":"BadPeriod","parameters":{)"
        R"("signal_col":"signal","period":"1"}})"
        R"(],"links":[{"start_node":336,"end_node":337}]})";

    cyxwiz::PipelineExecutor bad_decomposition_period_executor;
    Check(!bad_decomposition_period_executor.ExecutePipeline(
              bad_decomposition_period_json),
          "TimeSeriesDecomposition period 1 should fail validation");
    Check(bad_decomposition_period_executor.GetLastError().find(
              "TimeSeriesDecomposition period must be an integer >= -1 except 0, 1") !=
              std::string::npos,
          "TimeSeriesDecomposition period validation should be specific: " +
              bad_decomposition_period_executor.GetLastError());

    const std::string missing_ts_window_target_json =
        R"({"nodes":[)"
        R"({"id":172,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":173,"type":"TSWindow","name":"MissingTarget","parameters":{)"
        R"("window_size":"2","stride":"1"}})"
        R"(],"links":[{"start_node":172,"end_node":173}]})";

    cyxwiz::PipelineExecutor missing_ts_window_target_executor;
    Check(!missing_ts_window_target_executor.ExecutePipeline(
              missing_ts_window_target_json),
          "TSWindow missing target_column should fail validation");
    Check(missing_ts_window_target_executor.GetLastError().find(
          "missing required parameter 'value_col'") != std::string::npos,
          "TSWindow missing target_column validation should be specific: " +
              missing_ts_window_target_executor.GetLastError());

    const std::string missing_ts_features_columns_json =
        R"({"nodes":[)"
        R"({"id":174,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":175,"type":"TSFeatures","name":"MissingColumns","parameters":{)"
        R"("rolling_window":"2"}})"
        R"(],"links":[{"start_node":174,"end_node":175}]})";

    cyxwiz::PipelineExecutor missing_ts_features_columns_executor;
    Check(!missing_ts_features_columns_executor.ExecutePipeline(
              missing_ts_features_columns_json),
          "TSFeatures missing columns should fail validation");
    Check(missing_ts_features_columns_executor.GetLastError().find(
          "missing required parameter 'value_col'") != std::string::npos,
          "TSFeatures missing columns validation should be specific: " +
              missing_ts_features_columns_executor.GetLastError());

    const std::string missing_ts_lag_columns_json =
        R"({"nodes":[)"
        R"({"id":176,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":177,"type":"TSLag","name":"MissingColumns","parameters":{)"
        R"("lag_periods":"1"}})"
        R"(],"links":[{"start_node":176,"end_node":177}]})";

    cyxwiz::PipelineExecutor missing_ts_lag_columns_executor;
    Check(!missing_ts_lag_columns_executor.ExecutePipeline(
              missing_ts_lag_columns_json),
          "TSLag missing columns should fail validation");
    Check(missing_ts_lag_columns_executor.GetLastError().find(
              "missing required parameter 'columns'") != std::string::npos,
          "TSLag missing columns validation should be specific: " +
              missing_ts_lag_columns_executor.GetLastError());

    const std::string missing_ts_diff_columns_json =
        R"({"nodes":[)"
        R"({"id":178,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":179,"type":"TSDiff","name":"MissingColumns","parameters":{)"
        R"("order":"1"}})"
        R"(],"links":[{"start_node":178,"end_node":179}]})";

    cyxwiz::PipelineExecutor missing_ts_diff_columns_executor;
    Check(!missing_ts_diff_columns_executor.ExecutePipeline(
              missing_ts_diff_columns_json),
          "TSDiff missing columns should fail validation");
    Check(missing_ts_diff_columns_executor.GetLastError().find(
          "missing required parameter 'value_col'") != std::string::npos,
          "TSDiff missing columns validation should be specific: " +
              missing_ts_diff_columns_executor.GetLastError());

    const std::string bad_crop_json =
        R"({"nodes":[)"
        R"({"id":17,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":18,"type":"TableCropper","name":"BadCrop","parameters":{)"
        R"("start_row":"-2","end_row":"10"}})"
        R"(],"links":[{"start_node":17,"end_node":18}]})";

    cyxwiz::PipelineExecutor bad_crop_executor;
    Check(!bad_crop_executor.ExecutePipeline(bad_crop_json),
          "TableCropper bad start_row should fail validation");
    Check(bad_crop_executor.GetLastError().find(
              "TableCropper start_row must be an integer >= 0") !=
              std::string::npos,
          "bad TableCropper validation should be specific: " +
              bad_crop_executor.GetLastError());

    const std::string missing_filter_condition_json =
        R"({"nodes":[)"
        R"({"id":19,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":20,"type":"FilterRows","name":"MissingCondition","parameters":{}})"
        R"(],"links":[{"start_node":19,"end_node":20}]})";

    cyxwiz::PipelineExecutor missing_filter_executor;
    Check(!missing_filter_executor.ExecutePipeline(missing_filter_condition_json),
          "FilterRows missing condition should fail validation");
    Check(missing_filter_executor.GetLastError().find(
              "missing required parameter 'condition'") != std::string::npos,
          "FilterRows missing condition validation should be specific: " +
              missing_filter_executor.GetLastError());

    const std::string filter_rows_json =
        R"({"nodes":[)"
        R"({"id":188,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":189,"type":"FilterRows","name":"Filter","parameters":{)"
        R"("condition":"x >= 2 AND y < 30"}})"
        R"(],"links":[{"start_node":188,"end_node":189}]})";

    cyxwiz::PipelineExecutor filter_rows_executor;
    Check(filter_rows_executor.ExecutePipeline(filter_rows_json),
          "FilterRows should parse, validate, and quote numeric conditions: " +
              filter_rows_executor.GetLastError());
    auto filtered = registry.GetArrowDataset("ds_filter_189");
    Check(filtered != nullptr, "FilterRows output dataset is registered");
    auto filtered_table = filtered->GetArrowTable();
    Check(filtered_table != nullptr, "FilterRows output table exists");
    Check(filtered_table->num_rows() == 1,
          "FilterRows numeric condition should keep one matching row");
    Check(ReadNumericValue(filtered_table, "x", 0) == 2.0,
          "FilterRows numeric condition should keep the expected row");

    const std::string filter_simple_equality_json =
        R"({"nodes":[)"
        R"({"id":196,"type":"DataInput","name":"NullableInput","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(missing_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":197,"type":"FilterRows","name":"FilterEquality","parameters":{)"
        R"("condition":"x = 1"}})"
        R"(],"links":[{"start_node":196,"end_node":197}]})";

    cyxwiz::PipelineExecutor filter_simple_equality_executor;
    Check(filter_simple_equality_executor.ExecutePipeline(
              filter_simple_equality_json),
          "FilterRows typed scalar equality should execute through the "
          "Arrow-native path: " +
              filter_simple_equality_executor.GetLastError());
    auto equality_filtered = registry.GetArrowDataset("ds_filter_197");
    Check(equality_filtered != nullptr,
          "FilterRows equality output dataset is registered");
    auto equality_filtered_table = equality_filtered->GetArrowTable();
    Check(equality_filtered_table != nullptr,
          "FilterRows equality output table exists");
    Check(equality_filtered_table->num_rows() == 1,
          "FilterRows equality should keep one row and drop null comparisons");
    Check(equality_filtered_table->schema()->Equals(
              *registry.GetArrowDataset("ds_datainput_196")
                   ->GetArrowTable()
                   ->schema()),
          "FilterRows Arrow-native equality preserves schema and column order");
    Check(ReadNumericValue(equality_filtered_table, "x", 0) == 1.0,
          "FilterRows equality keeps the expected numeric row");

    const std::string filter_string_json =
        R"({"nodes":[)"
        R"({"id":190,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":191,"type":"FilterRows","name":"FilterString","parameters":{)"
        R"("condition":"phrase = 'tea cup'"}})"
        R"(],"links":[{"start_node":190,"end_node":191}]})";

    cyxwiz::PipelineExecutor filter_string_executor;
    Check(filter_string_executor.ExecutePipeline(filter_string_json),
          "FilterRows should parse and quote string conditions: " +
              filter_string_executor.GetLastError());
    auto string_filtered = registry.GetArrowDataset("ds_filter_191");
    Check(string_filtered != nullptr,
          "FilterRows string output dataset is registered");
    auto string_filtered_table = string_filtered->GetArrowTable();
    Check(string_filtered_table != nullptr,
          "FilterRows string output table exists");
    Check(string_filtered_table->num_rows() == 1,
          "FilterRows string condition should keep one matching row");
    Check(ReadStringValue(string_filtered_table, "phrase", 0) == "tea cup",
          "FilterRows string condition should keep the expected row");

    // The Row Filter dialog's condition ("quoted" names) runs the same way.
    {
        cyxwiz::FilterRow row;
        row.column = "phrase";
        row.kind = cyxwiz::FilterValueKind::Text;
        row.value = "tea cup";
        nlohmann::json graph = nlohmann::json::parse(filter_string_json);
        graph["nodes"][1]["id"] = 198;
        graph["nodes"][1]["parameters"]["condition"] = cyxwiz::BuildFilterCondition({row});
        graph["links"][0]["end_node"] = 198;
        cyxwiz::PipelineExecutor dialog_executor;
        Check(dialog_executor.ExecutePipeline(graph.dump()),
              "the dialog's condition runs: " + dialog_executor.GetLastError());
        auto dialog_filtered = registry.GetArrowDataset("ds_filter_198");
        Check(dialog_filtered && dialog_filtered->GetArrowTable()->num_rows() == 1,
              "the dialog's condition keeps the matching row");
    }

    // is empty / is not empty: a missing number, and missing or '' text.
    {
        const fs::path empty_csv = fs::temp_directory_path() / "cyxwiz_filter_empty.csv";
        {
            std::ofstream out(empty_csv);
            out << "name,score\na,1\n,2\nc,\nd,4\n";
        }
        const auto run = [&](int id, const std::string& condition) -> int64_t {
            nlohmann::json graph = {
                {"nodes", nlohmann::json::array({
                    {{"id", id}, {"type", "DataInput"}, {"name", "Input"},
                     {"parameters", {{"source_type", "file"}, {"file_path", empty_csv.string()},
                                     {"type", "csv"}, {"has_header", "true"}}}},
                    {{"id", id + 1}, {"type", "FilterRows"}, {"name", "Filter"},
                     {"parameters", {{"condition", condition}}}}})},
                {"links", nlohmann::json::array({{{"start_node", id}, {"end_node", id + 1}}})}};
            cyxwiz::PipelineExecutor executor;
            if (!executor.ExecutePipeline(graph.dump())) {
                std::cerr << condition << ": " << executor.GetLastError() << "\n";
                return -1;
            }
            auto out = registry.GetArrowDataset("ds_filter_" + std::to_string(id + 1));
            return out ? out->GetArrowTable()->num_rows() : -1;
        };
        Check(run(93101, "\"name\" IS NOT EMPTY") == 3, "text that is not empty: 3 of 4 rows");
        Check(run(93103, "name is empty") == 1, "empty text ('' or missing): 1 row");
        Check(run(93105, "\"score\" IS EMPTY") == 1, "a missing number: 1 row");
        Check(run(93107, "name IS EMPTY OR score IS EMPTY") == 2, "either empty: 2 rows");
        Check(run(93109, "score IS NOT EMPTY AND score >= 2") == 2, "an empty test joins comparisons");
        Check(run(93111, "score IS 5") == -1, "IS needs EMPTY");
        fs::remove(empty_csv);
    }

    // NaN in a number column is a missing value, as training counts it: the
    // Row Filter's IS EMPTY / IS NOT EMPTY see it, and Missing Value fills it
    // (its mean leaves the NaN out). A Parquet file keeps NaN as NaN.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const fs::path nan_parquet = fs::temp_directory_path() / "cyxwiz_nan_missing.parquet";
        {
            arrow::DoubleBuilder score;
            (void)score.AppendValues({1.0, nan, 3.0, 5.0});
            (void)score.AppendNull();
            arrow::Int64Builder label;
            (void)label.AppendValues({0, 1, 0, 1, 0});
            std::shared_ptr<arrow::Array> score_array, label_array;
            (void)score.Finish(&score_array);
            (void)label.Finish(&label_array);
            auto nan_table = arrow::Table::Make(
                arrow::schema({arrow::field("score", arrow::float64()), arrow::field("label", arrow::int64())}),
                {score_array, label_array});
            cyxwiz::ArrowDataset source(nan_table, "nan_missing_source");
            Check(source.ExportParquet(nan_parquet.string()), "the NaN Parquet fixture is written");
        }
        const auto input = [&](int id) {
            return nlohmann::json{{"id", id}, {"type", "DataInput"}, {"name", "Input"},
                                  {"parameters", {{"source_type", "file"}, {"file_path", nan_parquet.string()},
                                                  {"type", "parquet"}}}};
        };
        const auto filter = [&](int id, const std::string& condition) -> int64_t {
            nlohmann::json graph = {
                {"nodes", nlohmann::json::array({input(id), {{"id", id + 1}, {"type", "FilterRows"}, {"name", "Filter"},
                                                             {"parameters", {{"condition", condition}}}}})},
                {"links", nlohmann::json::array({{{"start_node", id}, {"end_node", id + 1}}})}};
            cyxwiz::PipelineExecutor executor;
            if (!executor.ExecutePipeline(graph.dump())) {
                std::cerr << condition << ": " << executor.GetLastError() << "\n";
                return -1;
            }
            auto out = registry.GetArrowDataset("ds_filter_" + std::to_string(id + 1));
            return out ? out->GetArrowTable()->num_rows() : -1;
        };
        Check(filter(93121, "score IS NOT EMPTY") == 3, "a NaN number is empty: IS NOT EMPTY keeps 3 of 5 rows");
        Check(filter(93123, "score IS EMPTY") == 2, "IS EMPTY finds the empty cell and the NaN");
        Check(filter(93127, "score > 1") == 2, "a missing score cannot exceed a threshold");
        Check(filter(93129, "score != 3") == 2, "neither NaN nor null counts as an unequal number");
        Check(filter(93133, "score > 1 OR score IS EMPTY") == 4, "an explicit empty branch keeps missing scores");
        Check(filter(93135, "score = 3") == 1, "numeric equality excludes NaN and null");
        Check(filter(93137, "label = 1") == 2, "integer equality keeps every matching row");
        {
            nlohmann::json graph = {
                {"nodes", nlohmann::json::array({input(93125), {{"id", 93126}, {"type", "FillMissing"}, {"name", "Fill"},
                                                                {"parameters", {{"strategy", "mean"},
                                                                                {"columns", "score"},
                                                                                {"label_col", "label"}}}}})},
                {"links", nlohmann::json::array({{{"start_node", 93125}, {"end_node", 93126}}})}};
            cyxwiz::PipelineExecutor fill_executor;
            Check(fill_executor.ExecutePipeline(graph.dump()),
                  "Missing Value runs on a NaN column: " + fill_executor.GetLastError());
            auto out = registry.GetArrowDataset("ds_fillmissing_93126");
            const auto filled_nan = out ? out->GetArrowTable() : nullptr;
            bool filled = filled_nan && filled_nan->num_rows() == 5;
            for (int64_t r = 0; filled && r < 5; ++r) {
                const double v = ReadNumericValue(filled_nan, "score", r);
                const double want = r == 0 ? 1.0 : r == 2 ? 3.0 : r == 3 ? 5.0 : 3.0;  // mean of 1, 3, 5
                filled = !std::isnan(v) && std::fabs(v - want) < 1e-9;
                if (!filled) std::cerr << "  row " << r << ": " << v << "\n";
            }
            Check(filled, "Missing Value fills the NaN and the empty cell with the mean of the numbers (3)");
        }
        std::error_code ec;
        fs::remove(nan_parquet, ec);
    }

    // Column names with a comma or edge spaces, quoted in Missing Value's
    // column list (the one-click fix writes them so): both are filled, the
    // unlisted column is left as it is.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const fs::path odd_parquet = fs::temp_directory_path() / "cyxwiz_odd_names_missing.parquet";
        {
            arrow::DoubleBuilder income, pad, other;
            (void)income.AppendValues({2.0, nan, 4.0});
            (void)pad.AppendValues({10.0, 20.0});
            (void)pad.AppendNull();
            (void)other.AppendValues({1.0, nan, 1.0});
            arrow::Int64Builder label;
            (void)label.AppendValues({0, 1, 0});
            std::shared_ptr<arrow::Array> income_array, pad_array, other_array, label_array;
            (void)income.Finish(&income_array);
            (void)pad.Finish(&pad_array);
            (void)other.Finish(&other_array);
            (void)label.Finish(&label_array);
            auto odd_table = arrow::Table::Make(
                arrow::schema({arrow::field("income, net", arrow::float64()), arrow::field(" pad", arrow::float64()),
                               arrow::field("other", arrow::float64()), arrow::field("label", arrow::int64())}),
                {income_array, pad_array, other_array, label_array});
            cyxwiz::ArrowDataset source(odd_table, "odd_names_missing_source");
            Check(source.ExportParquet(odd_parquet.string()), "the odd-names Parquet fixture is written");
        }
        nlohmann::json graph = {
            {"nodes", nlohmann::json::array(
                          {{{"id", 93131}, {"type", "DataInput"}, {"name", "Input"},
                            {"parameters", {{"source_type", "file"}, {"file_path", odd_parquet.string()},
                                            {"type", "parquet"}}}},
                           {{"id", 93132}, {"type", "FillMissing"}, {"name", "Fill"},
                            {"parameters", {{"strategy", "mean"},
                                            {"columns", "\"income, net\", \" pad\""},
                                            {"label_col", "label"}}}}})},
            {"links", nlohmann::json::array({{{"start_node", 93131}, {"end_node", 93132}}})}};
        cyxwiz::PipelineExecutor odd_executor;
        Check(odd_executor.ExecutePipeline(graph.dump()),
              "Missing Value reads quoted column names: " + odd_executor.GetLastError());
        auto out = registry.GetArrowDataset("ds_fillmissing_93132");
        const auto filled = out ? out->GetArrowTable() : nullptr;
        Check(filled && filled->num_rows() == 3, "the filled table keeps its 3 rows");
        if (filled) {
            Check(std::fabs(ReadNumericValue(filled, "income, net", 1) - 3.0) < 1e-9,
                  "'income, net' is filled with its mean (3)");
            Check(std::fabs(ReadNumericValue(filled, " pad", 2) - 15.0) < 1e-9, "' pad' is filled with its mean (15)");
            Check(std::isnan(ReadNumericValue(filled, "other", 1)), "a column not listed keeps its NaN");
        }
        std::error_code ec;
        fs::remove(odd_parquet, ec);
    }

    // A time series Data Input keeps its rows in the order of its time column.
    {
        const fs::path series_csv = fs::temp_directory_path() / "cyxwiz_time_series_order.csv";
        {
            std::ofstream out(series_csv);
            out << "date,sales\n2024-03-01,30\n2024-01-01,10\n,99\n2024-02-01,20\n";
        }
        const auto load = [&](int id, const std::string& time_column, std::string& error) {
            nlohmann::json graph = {
                {"nodes", nlohmann::json::array({
                    {{"id", id}, {"type", "DataInput"}, {"name", "Series"},
                     {"parameters", {{"source_type", "file"}, {"file_path", series_csv.string()}, {"type", "csv"},
                                     {"has_header", "true"}, {"file_category", "timeseries"},
                                     {"time_column", time_column}}}}})},
                {"links", nlohmann::json::array()}};
            cyxwiz::PipelineExecutor executor;
            const bool ok = executor.ExecutePipeline(graph.dump());
            error = executor.GetLastError();
            return ok ? registry.GetArrowDataset("ds_datainput_" + std::to_string(id)) : nullptr;
        };
        std::string error;
        auto sorted = load(93121, "date", error);
        Check(sorted != nullptr, "a time series loads sorted: " + error);
        const auto series_table = sorted->GetArrowTable();
        // Read as text: the registry narrows integer columns.
        std::string sales;
        const auto column = series_table->GetColumnByName("sales");
        for (int64_t i = 0; i < column->length(); ++i) sales += (*column->GetScalar(i))->ToString() + " ";
        Check(sales == "10 20 30 99 ", "rows in date order, the missing date last (got " + sales + ")");
        auto unsorted = load(93123, "", error);
        Check(unsorted && unsorted->GetArrowTable()->num_rows() == 4, "no time column keeps the file's order");
        Check(!load(93125, "when", error) && error.find("when") != std::string::npos,
              "an unknown time column is refused by name: " + error);
        fs::remove(series_csv);
    }

    const std::string filter_missing_column_json =
        R"({"nodes":[)"
        R"({"id":192,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":193,"type":"FilterRows","name":"FilterMissing","parameters":{)"
        R"("condition":"missing = 1"}})"
        R"(],"links":[{"start_node":192,"end_node":193}]})";

    cyxwiz::PipelineExecutor filter_missing_column_executor;
    Check(!filter_missing_column_executor.ExecutePipeline(
              filter_missing_column_json),
          "FilterRows missing column should fail schema validation");
    Check(filter_missing_column_executor.GetLastError().find(
              "FilterRows: column 'missing' not found") != std::string::npos,
          "FilterRows missing column error should be specific: " +
              filter_missing_column_executor.GetLastError());

    const std::string filter_raw_sql_json =
        R"({"nodes":[)"
        R"({"id":194,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":195,"type":"FilterRows","name":"FilterRaw","parameters":{)"
        R"("condition":"x > 1; DROP TABLE temp"}})"
        R"(],"links":[{"start_node":194,"end_node":195}]})";

    cyxwiz::PipelineExecutor filter_raw_sql_executor;
    Check(!filter_raw_sql_executor.ExecutePipeline(filter_raw_sql_json),
          "FilterRows raw SQL tokens should fail before query construction");
    Check(filter_raw_sql_executor.GetLastError().find(
              "FilterRows: unsupported token ';'") != std::string::npos,
          "FilterRows raw SQL token error should be specific: " +
              filter_raw_sql_executor.GetLastError());

    const std::string missing_join_column_json =
        R"({"nodes":[)"
        R"({"id":21,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":"left.csv","type":"csv"}},)"
        R"({"id":22,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":"right.csv","type":"csv"}},)"
        R"({"id":23,"type":"Join","name":"Join","parameters":{}})"
        R"(],"links":[{"start_node":21,"end_node":23},{"start_node":22,"end_node":23}]})";

    cyxwiz::PipelineExecutor missing_join_executor;
    Check(!missing_join_executor.ExecutePipeline(missing_join_column_json),
          "Join missing left_on/right_on should fail validation");
    Check(missing_join_executor.GetLastError().find(
              "missing required parameter 'left_on'") != std::string::npos,
          "Join missing left_on validation should be specific: " +
              missing_join_executor.GetLastError());

    const std::string join_json =
        R"({"nodes":[)"
        R"({"id":101,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":102,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":103,"type":"Join","name":"Join","parameters":{)"
        R"("on_column":" x ","join_type":"outer"}})"
        R"(],"links":[{"start_node":101,"end_node":103},{"start_node":102,"end_node":103}]})";

    cyxwiz::PipelineExecutor join_executor;
    Check(join_executor.ExecutePipeline(join_json),
          "Join should preserve the legacy shared-key on_column alias: " +
              join_executor.GetLastError());
    auto joined = registry.GetArrowDataset("ds_join_103");
    Check(joined != nullptr, "Join output dataset is registered");
    auto joined_table = joined->GetArrowTable();
    Check(joined_table != nullptr, "Join output table exists");
    Check(joined_table->num_rows() == 3,
          "Join on x should match all rows in the self-join fixture");

    // TOFIX154: the same self-join over two disk inputs under a tiny budget
    // goes to a file; the repeated column name x is renamed, not refused.
    {
        std::string disk_join_json = join_json;
        for (size_t at = 0; (at = disk_join_json.find(R"("has_header":"true")", at)) != std::string::npos;) {
            disk_join_json.insert(at, R"("force_disk_backed":"true",)");
            at += 60;
        }
        cyxwiz::SetDataBudgetBytes(1);
        cyxwiz::PipelineExecutor disk_join;
        Check(disk_join.ExecutePipeline(disk_join_json),
              "a join of two disk inputs with a shared key name runs: " + disk_join.GetLastError());
        const auto facts = disk_join.GetNodeRunFacts();
        Check(facts.count(103) && facts.at(103).rows == 3, "the disk join matches every row");
        Check(registry.IsParquetBackedDataset("ds_join_103"), "the disk join result stays on disk");
        cyxwiz::SetDataBudgetBytes(0);
        registry.UnregisterTabularDataset("ds_join_103");
    }

    const fs::path join_left_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_join_left.csv";
    const fs::path join_right_csv_path =
        fs::temp_directory_path() / "cyxwiz_pipeline_executor_join_right.csv";
    {
        std::ofstream csv(join_left_csv_path);
        csv << "left_id,left_value\n";
        csv << "1,alpha\n";
        csv << "2,beta\n";
    }
    {
        std::ofstream csv(join_right_csv_path);
        csv << "right_id,right_value\n";
        csv << "2,two\n";
        csv << "3,three\n";
    }

    const std::string asymmetric_join_json =
        R"({"nodes":[)"
        R"({"id":92100,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(join_left_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":92101,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(join_right_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":92102,"type":"Join","name":"Join","parameters":{)"
        R"("left_on":"left_id","right_on":"right_id","join_type":"inner"}})"
        R"(],"links":[)"
        R"({"start_node":92101,"end_node":92102,"end_pin":7002},)"
        R"({"start_node":92100,"end_node":92102,"end_pin":7001})"
        R"(]})";

    cyxwiz::PipelineExecutor asymmetric_join_executor;
    Check(asymmetric_join_executor.ExecutePipeline(asymmetric_join_json),
          "Join should honor target-pin order and differently named keys: " +
              asymmetric_join_executor.GetLastError());
    auto asymmetric_joined = registry.GetArrowDataset("ds_join_92102");
    Check(asymmetric_joined != nullptr,
          "asymmetric Join output dataset is registered");
    auto asymmetric_joined_table = asymmetric_joined->GetArrowTable();
    Check(asymmetric_joined_table != nullptr &&
              asymmetric_joined_table->num_rows() == 1,
          "asymmetric Join should retain the one matching row");
    Check(ReadStringValue(asymmetric_joined_table, "left_value", 0) == "beta" &&
              ReadStringValue(asymmetric_joined_table, "right_value", 0) == "two",
          "asymmetric Join should preserve the expected left/right row values");

    registry.UnloadDataset("ds_datainput_92100");
    registry.UnloadDataset("ds_datainput_92101");
    registry.UnloadDataset("ds_join_92102");
    fs::remove(join_left_csv_path);
    fs::remove(join_right_csv_path);

    const std::string duplicate_join_pin_json =
        R"({"nodes":[)"
        R"({"id":92200,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":"left.csv","type":"csv"}},)"
        R"({"id":92201,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":"right.csv","type":"csv"}},)"
        R"({"id":92202,"type":"Join","name":"Join","parameters":{)"
        R"("left_on":"x","right_on":"x","join_type":"inner"}})"
        R"(],"links":[)"
        R"({"start_node":92200,"end_node":92202,"end_pin":7100},)"
        R"({"start_node":92201,"end_node":92202,"end_pin":7100})"
        R"(]})";

    cyxwiz::PipelineExecutor duplicate_join_pin_executor;
    Check(!duplicate_join_pin_executor.ExecutePipeline(duplicate_join_pin_json),
          "Join duplicate target-pin wiring should fail closed");
    Check(duplicate_join_pin_executor.GetLastError().find(
              "multiple links targeting input pin 7100") != std::string::npos,
          "Join duplicate target-pin error should be specific: " +
              duplicate_join_pin_executor.GetLastError());
    Check(registry.GetArrowDataset("ds_datainput_92200") == nullptr,
          "duplicate target-pin wiring should fail before loading data");

    const std::string bad_join_type_json =
        R"({"nodes":[)"
        R"({"id":111,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":112,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":113,"type":"Join","name":"JoinBadType","parameters":{)"
        R"("on_column":"x","join_type":"sideways"}})"
        R"(],"links":[{"start_node":111,"end_node":113},{"start_node":112,"end_node":113}]})";

    cyxwiz::PipelineExecutor bad_join_type_executor;
    Check(!bad_join_type_executor.ExecutePipeline(bad_join_type_json),
          "Join unsupported join_type should fail validation");
    Check(bad_join_type_executor.GetLastError().find(
              "Join join_type 'sideways' is not supported") != std::string::npos,
          "Join unsupported join_type error should be specific: " +
              bad_join_type_executor.GetLastError());

    const std::string missing_join_input_column_json =
        R"({"nodes":[)"
        R"({"id":104,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":105,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":106,"type":"Join","name":"JoinMissing","parameters":{)"
        R"("on_column":"missing","join_type":"INNER"}})"
        R"(],"links":[{"start_node":104,"end_node":106},{"start_node":105,"end_node":106}]})";

    cyxwiz::PipelineExecutor missing_join_input_column_executor;
    Check(!missing_join_input_column_executor.ExecutePipeline(
              missing_join_input_column_json),
          "Join missing input column should fail schema validation");
    Check(missing_join_input_column_executor.GetLastError().find(
              "Join: column 'missing' not found in left input") !=
              std::string::npos,
          "Join missing column error should be specific: " +
              missing_join_input_column_executor.GetLastError());

    const std::string missing_poly_columns_json =
        R"({"nodes":[)"
        R"({"id":24,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":25,"type":"PolynomialFeatures","name":"MissingPolyColumns","parameters":{)"
        R"("degree":"2"}})"
        R"(],"links":[{"start_node":24,"end_node":25}]})";

    cyxwiz::PipelineExecutor missing_poly_columns_executor;
    Check(!missing_poly_columns_executor.ExecutePipeline(missing_poly_columns_json),
          "PolynomialFeatures missing columns should fail validation");
    Check(missing_poly_columns_executor.GetLastError().find(
              "missing required parameter 'columns'") != std::string::npos,
          "PolynomialFeatures missing columns validation should be specific: " +
              missing_poly_columns_executor.GetLastError());

    const std::string unknown_node_json =
        R"({"nodes":[)"
        R"({"id":26,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":27,"type":"DefinitelyMissingNode","name":"Unknown","parameters":{}})"
        R"(],"links":[{"start_node":26,"end_node":27}]})";

    cyxwiz::PipelineExecutor unknown_node_executor;
    Check(!unknown_node_executor.ExecutePipeline(unknown_node_json),
          "unknown node type should fail validation");
    Check(unknown_node_executor.GetLastError().find(
              "unsupported node type 'DefinitelyMissingNode'") !=
              std::string::npos,
          "unknown node validation should be specific: " +
              unknown_node_executor.GetLastError());

    const std::string parquet_input_json =
        R"({"nodes":[)"
        R"({"id":28,"type":"ParquetInput","name":"Parquet","parameters":{)"
        R"("file_path":"ignored.parquet"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor parquet_input_executor;
    Check(!parquet_input_executor.ExecutePipeline(parquet_input_json),
          "legacy ParquetInput source should route to the DataInput loader");
    Check(parquet_input_executor.GetLastError().find(
              "legacy ParquetInput execution is not implemented") ==
              std::string::npos,
          "ParquetInput should no longer use fail-closed runtime support: " +
              parquet_input_executor.GetLastError());

    const std::string bad_output_format_json =
        R"({"nodes":[)"
        R"({"id":29,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":30,"type":"DataOutput","name":"BadOutput","parameters":{)"
        R"("file_path":"ignored.xml","format":"xml"}})"
        R"(],"links":[{"start_node":29,"end_node":30}]})";

    cyxwiz::PipelineExecutor bad_output_format_executor;
    Check(!bad_output_format_executor.ExecutePipeline(bad_output_format_json),
          "DataOutput bad format should fail validation");
    Check(bad_output_format_executor.GetLastError().find(
              "DataOutput format 'xml' is not supported") != std::string::npos,
          "bad DataOutput format validation should be specific: " +
              bad_output_format_executor.GetLastError());

    const std::string json_output_format_json =
        R"({"nodes":[)"
        R"({"id":364,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":365,"type":"DataOutput","name":"JsonOutput","parameters":{)"
        R"("file_path":"ignored.json","format":"json"}})"
        R"(],"links":[{"start_node":364,"end_node":365}]})";

    cyxwiz::PipelineExecutor json_output_format_executor;
    Check(!json_output_format_executor.ExecutePipeline(json_output_format_json),
          "DataOutput json format should fail validation until JSON export is real");
    Check(json_output_format_executor.GetLastError().find(
              "DataOutput format 'json' is not supported") != std::string::npos,
          "DataOutput json format validation should be specific: " +
              json_output_format_executor.GetLastError());

    const std::string json_output_file_type_json =
        R"({"nodes":[)"
        R"({"id":368,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":369,"type":"DataOutput","name":"JsonOutput","parameters":{)"
        R"("file_path":"ignored.json","file_type":"json"}})"
        R"(],"links":[{"start_node":368,"end_node":369}]})";

    cyxwiz::PipelineExecutor json_output_file_type_executor;
    Check(!json_output_file_type_executor.ExecutePipeline(
              json_output_file_type_json),
          "DataOutput json file_type should fail validation until JSON export is real");
    Check(json_output_file_type_executor.GetLastError().find(
              "DataOutput file_type 'json' is not supported") !=
              std::string::npos,
          "DataOutput json file_type validation should be specific: " +
              json_output_file_type_executor.GetLastError());

    const std::string data_output_conflicting_format_json =
        R"({"nodes":[)"
        R"({"id":370,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":371,"type":"DataOutput","name":"Output","parameters":{)"
        R"("file_path":"ignored.csv","format":"csv","file_type":"parquet"}})"
        R"(],"links":[{"start_node":370,"end_node":371}]})";

    cyxwiz::PipelineExecutor data_output_conflicting_format_executor;
    Check(!data_output_conflicting_format_executor.ExecutePipeline(
              data_output_conflicting_format_json),
          "DataOutput conflicting format aliases should fail validation");
    Check(data_output_conflicting_format_executor.GetLastError().find(
              "DataOutput format and file_type disagree") != std::string::npos,
          "DataOutput conflicting format validation should be specific: " +
              data_output_conflicting_format_executor.GetLastError());

    const std::string missing_output_path_json =
        R"({"nodes":[)"
        R"({"id":31,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":32,"type":"DataOutput","name":"MissingOutputPath","parameters":{)"
        R"("format":"csv"}})"
        R"(],"links":[{"start_node":31,"end_node":32}]})";

    cyxwiz::PipelineExecutor missing_output_path_executor;
    missing_output_path_executor.SetExportRoot(default_export_root.string());
    Check(missing_output_path_executor.ExecutePipeline(missing_output_path_json),
          "DataOutput should create a default working-directory file when no path is supplied: " +
              missing_output_path_executor.GetLastError());
    Check(fs::exists(data_output_default_csv_path),
          "DataOutput missing file_path should create a default CSV file");

    const std::string data_output_mixed_case_json =
        R"({"nodes":[)"
        R"({"id":325,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"FILE","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"CSV","has_header":"TRUE"}},)"
        R"({"id":326,"type":"DataOutput","name":"Output","parameters":{)"
        R"("file_path":")" +
        JsonEscapePath(data_output_mixed_case_csv_path.string()) +
        R"(","format":"CSV"}})"
        R"(],"links":[{"start_node":325,"end_node":326}]})";

    cyxwiz::PipelineExecutor data_output_mixed_case_executor;
    Check(data_output_mixed_case_executor.ExecutePipeline(
              data_output_mixed_case_json),
          "DataInput/DataOutput should normalize accepted enum values before execution: " +
              data_output_mixed_case_executor.GetLastError());
    Check(fs::exists(data_output_mixed_case_csv_path),
          "DataOutput mixed-case CSV format should create the output file");

    const std::string data_output_path_alias_json =
        R"({"nodes":[)"
        R"({"id":432,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":433,"type":"DataOutput","name":"Output","parameters":{)"
        R"("path":")" +
        JsonEscapePath(data_output_path_alias_csv_path.string()) +
        R"(","format":"csv"}})"
        R"(],"links":[{"start_node":432,"end_node":433}]})";

    cyxwiz::PipelineExecutor data_output_path_alias_executor;
    Check(data_output_path_alias_executor.ExecutePipeline(
              data_output_path_alias_json),
          "DataOutput should accept path as file_path alias: " +
              data_output_path_alias_executor.GetLastError());
    Check(fs::exists(data_output_path_alias_csv_path),
          "DataOutput path alias should create the output file");

    const std::string data_output_file_type_parquet_json =
        R"({"nodes":[)"
        R"({"id":372,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":373,"type":"DataOutput","name":"Output","parameters":{)"
        R"("file_path":")" +
        JsonEscapePath(data_output_file_type_parquet_path.string()) +
        R"(","file_type":"PARQUET"}})"
        R"(],"links":[{"start_node":372,"end_node":373}]})";

    cyxwiz::PipelineExecutor data_output_file_type_parquet_executor;
    Check(data_output_file_type_parquet_executor.ExecutePipeline(
              data_output_file_type_parquet_json),
          "DataOutput should honor UI-authored file_type parquet: " +
              data_output_file_type_parquet_executor.GetLastError());
    Check(fs::exists(data_output_file_type_parquet_path),
          "DataOutput file_type parquet should create the output file");

    const std::string data_convert_json =
        R"({"nodes":[)"
        R"({"id":374,"type":"DataConvert","name":"Convert","parameters":{)"
        R"("input_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","output_path":")" +
        JsonEscapePath(data_convert_parquet_path.string()) +
        R"(","delimiter":"auto","input_format":"csv","output_format":"parquet",)"
        R"("overwrite":"true","write_manifest":"true"}},)"
        R"({"id":375,"type":"DataOutput","name":"Export","parameters":{)"
        R"("file_path":")" +
        JsonEscapePath(data_convert_export_csv_path.string()) +
        R"(","format":"csv"}})"
        R"(],"links":[{"start_node":374,"end_node":375}]})";

    cyxwiz::PipelineExecutor data_convert_executor;
    Check(data_convert_executor.ExecutePipeline(data_convert_json),
          "DataConvert should execute in PipelineExecutor and feed downstream nodes: " +
              data_convert_executor.GetLastError());
    Check(fs::exists(data_convert_parquet_path),
          "DataConvert pipeline should create Parquet output");
    Check(fs::exists(data_convert_parquet_path.string() + ".manifest.json"),
          "DataConvert pipeline should create sidecar manifest");
    Check(fs::exists(data_convert_export_csv_path),
          "DataConvert pipeline output should be consumable by DataOutput");
    auto data_convert_dataset =
        registry.GetArrowDataset("ds_dataconvert_374");
    Check(data_convert_dataset != nullptr,
          "DataConvert pipeline should register output dataset");
    Check(data_convert_dataset->GetNumRows() == 3,
          "DataConvert registered dataset should preserve row count");

    const std::string data_convert_from_dataset_json =
        R"({"nodes":[)"
        R"({"id":376,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":377,"type":"DataConvert","name":"Convert","parameters":{)"
        R"("output_path":")" +
        JsonEscapePath(data_convert_from_dataset_parquet_path.string()) +
        R"(","output_format":"parquet","overwrite":"true","write_manifest":"true"}})"
        R"(],"links":[{"start_node":376,"end_node":377}]})";

    cyxwiz::PipelineExecutor data_convert_from_dataset_executor;
    Check(data_convert_from_dataset_executor.ExecutePipeline(
              data_convert_from_dataset_json),
          "DataConvert should accept an upstream dataset without input_path: " +
              data_convert_from_dataset_executor.GetLastError());
    Check(fs::exists(data_convert_from_dataset_parquet_path),
          "DataConvert upstream dataset pipeline should create Parquet output");
    auto data_convert_from_dataset =
        registry.GetArrowDataset("ds_dataconvert_377");
    Check(data_convert_from_dataset != nullptr,
          "DataConvert upstream dataset pipeline should register output dataset");
    Check(data_convert_from_dataset->GetNumRows() == 3,
          "DataConvert upstream dataset output should preserve row count");

    const std::string column_appender_json =
        R"({"nodes":[)"
        R"({"id":33,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":133,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":34,"type":"ColumnAppender","name":"AppendColumns","parameters":{)"
        R"("suffix":"_copy"}})"
        R"(],"links":[{"start_node":33,"end_node":34},{"start_node":133,"end_node":34}]})";

    cyxwiz::PipelineExecutor column_appender_executor;
    Check(column_appender_executor.ExecutePipeline(column_appender_json),
          "ColumnAppender should append schema-compatible input columns: " +
              column_appender_executor.GetLastError());
    auto column_appended = registry.GetArrowDataset("ds_column_append_34");
    Check(column_appended != nullptr,
          "ColumnAppender output dataset is registered");
    auto column_appended_table = column_appended->GetArrowTable();
    Check(column_appended_table != nullptr, "ColumnAppender output table exists");
    Check(column_appended_table->num_columns() == 4,
          "ColumnAppender should append both right input columns");
    Check(column_appended_table->schema()->GetFieldIndex("x_copy") >= 0,
          "ColumnAppender should suffix duplicate right column names");
    Check(ReadNumericValue(column_appended_table, "y_copy", 2) == 30.0,
          "ColumnAppender should preserve right input values");

    const std::string row_appender_json =
        R"({"nodes":[)"
        R"({"id":530,"type":"DataInput","name":"Top","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":531,"type":"DataInput","name":"Bottom","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":532,"type":"RowAppender","name":"AppendRows","parameters":{}})"
        R"(],"links":[{"start_node":530,"end_node":532},{"start_node":531,"end_node":532}]})";

    cyxwiz::PipelineExecutor row_appender_executor;
    Check(row_appender_executor.ExecutePipeline(row_appender_json),
          "RowAppender should append schema-compatible input tables: " +
              row_appender_executor.GetLastError());
    auto row_appended = registry.GetArrowDataset("ds_row_append_532");
    Check(row_appended != nullptr, "RowAppender output dataset is registered");
    auto row_appended_table = row_appended->GetArrowTable();
    Check(row_appended_table != nullptr, "RowAppender output table exists");
    Check(row_appended_table->num_rows() == 6,
          "RowAppender should append rows from both inputs");
    Check(ReadNumericValue(row_appended_table, "x", 3) == 1.0,
          "RowAppender should preserve second input row order");

    const std::string export_csv_json =
        R"({"nodes":[)"
        R"({"id":35,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":36,"type":"ExportCSV","name":"Export","parameters":{)"
        R"("file_path":")" + JsonEscapePath(export_csv_path.string()) + R"("}})"
        R"(],"links":[{"start_node":35,"end_node":36}]})";

    cyxwiz::PipelineExecutor export_csv_executor;
    Check(export_csv_executor.ExecutePipeline(export_csv_json),
          "ExportCSV should write through DataRegistry: " +
              export_csv_executor.GetLastError());
    Check(fs::exists(export_csv_path), "ExportCSV should create the output file");
    {
        std::ifstream exported_csv(export_csv_path, std::ios::binary);
        const std::string exported_csv_body(
            (std::istreambuf_iterator<char>(exported_csv)),
            std::istreambuf_iterator<char>());
        const bool has_valid_header =
            exported_csv_body.find("x,y") != std::string::npos ||
            exported_csv_body.find("\"x\",\"y\"") != std::string::npos;
        Check(has_valid_header &&
                  exported_csv_body.find("1,10") != std::string::npos &&
                  exported_csv_body.find("3,30") != std::string::npos,
              "ExportCSV should serialize headers and all table rows, not "
              "create a header-only artifact");
    }

    const std::string export_csv_path_alias_json =
        R"({"nodes":[)"
        R"({"id":139,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":140,"type":"ExportCSV","name":"Export","parameters":{)"
        R"("path":")" + JsonEscapePath(export_csv_alias_path.string()) + R"("}})"
        R"(],"links":[{"start_node":139,"end_node":140}]})";

    cyxwiz::PipelineExecutor export_csv_path_alias_executor;
    Check(export_csv_path_alias_executor.ExecutePipeline(
              export_csv_path_alias_json),
          "ExportCSV should accept Data Studio path parameter: " +
              export_csv_path_alias_executor.GetLastError());
    Check(fs::exists(export_csv_alias_path),
          "ExportCSV path alias should create the output file");

    const std::string export_parquet_json =
        R"({"nodes":[)"
        R"({"id":571,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":572,"type":"ExportParquet","name":"Export","parameters":{)"
        R"("path":")" + JsonEscapePath(export_parquet_path.string()) + R"("}})"
        R"(],"links":[{"start_node":571,"end_node":572}]})";

    cyxwiz::PipelineExecutor export_parquet_executor;
    Check(export_parquet_executor.ExecutePipeline(export_parquet_json),
          "ExportParquet should write through DataRegistry: " +
              export_parquet_executor.GetLastError());
    Check(fs::exists(export_parquet_path),
          "ExportParquet should create the output file");
    auto exported_parquet =
        cyxwiz::ArrowDataset::FromParquet(export_parquet_path.string(),
                                          "exported_parquet_check");
    Check(exported_parquet != nullptr,
          "ExportParquet output should be readable as Arrow dataset");
    Check(exported_parquet->GetNumRows() == 3,
          "ExportParquet output should preserve row count");

    const std::string export_csv_default_json =
        R"({"nodes":[)"
        R"({"id":573,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":575,"type":"ExportCSV","name":"ExportDefault","parameters":{}})"
        R"(],"links":[{"start_node":573,"end_node":575}]})";

    cyxwiz::PipelineExecutor export_csv_default_executor;
    export_csv_default_executor.SetExportRoot(default_export_root.string());
    Check(export_csv_default_executor.ExecutePipeline(export_csv_default_json),
          "ExportCSV should create a default working-directory file when no path is supplied: " +
              export_csv_default_executor.GetLastError());
    Check(fs::exists(export_csv_default_path),
          "ExportCSV should create a default working-directory CSV file");

    fs::create_directories(export_parquet_dir);
    const fs::path export_parquet_dir_file =
        export_parquet_dir / "ds_datainput_574.parquet";
    const std::string export_parquet_dir_json =
        R"({"nodes":[)"
        R"({"id":574,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":576,"type":"ExportParquet","name":"ExportDir","parameters":{)"
        R"("path":")" + JsonEscapePath(export_parquet_dir.string()) + R"("}})"
        R"(],"links":[{"start_node":574,"end_node":576}]})";

    cyxwiz::PipelineExecutor export_parquet_dir_executor;
    Check(export_parquet_dir_executor.ExecutePipeline(export_parquet_dir_json),
          "ExportParquet should append a default filename when path is a directory: " +
              export_parquet_dir_executor.GetLastError());
    Check(fs::exists(export_parquet_dir_file),
          "ExportParquet directory path should create a Parquet file inside that directory");

    const std::string save_dataset_json =
        R"({"nodes":[)"
        R"({"id":135,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":136,"type":"SaveDataset","name":"Save","parameters":{)"
        R"("file_path":")" + JsonEscapePath(save_dataset_csv_path.string()) +
        R"(","format":"csv","name":"saved_alias"}})"
        R"(],"links":[{"start_node":135,"end_node":136}]})";

    cyxwiz::PipelineExecutor save_dataset_executor;
    Check(save_dataset_executor.ExecutePipeline(save_dataset_json),
          "SaveDataset should export when path is supplied: " +
              save_dataset_executor.GetLastError());
    Check(registry.GetArrowDataset("saved_alias") != nullptr,
          "SaveDataset should preserve legacy in-memory alias behavior");
    Check(fs::exists(save_dataset_csv_path),
          "SaveDataset file_path alias should create the CSV output file");

    const std::string save_dataset_file_type_parquet_json =
        R"({"nodes":[)"
        R"({"id":600,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":601,"type":"SaveDataset","name":"SaveParquet","parameters":{)"
        R"("file_path":")" + JsonEscapePath(save_dataset_file_type_parquet_path.string()) +
        R"(","file_type":"PARQUET","name":"saved_file_type_alias"}})"
        R"(],"links":[{"start_node":600,"end_node":601}]})";

    cyxwiz::PipelineExecutor save_dataset_file_type_parquet_executor;
    Check(save_dataset_file_type_parquet_executor.ExecutePipeline(
              save_dataset_file_type_parquet_json),
          "SaveDataset file_type alias should export Parquet: " +
              save_dataset_file_type_parquet_executor.GetLastError());
    Check(fs::exists(save_dataset_file_type_parquet_path),
          "SaveDataset file_type alias should create the Parquet output file");

    const std::string save_dataset_downstream_json =
        R"({"nodes":[)"
        R"({"id":361,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":362,"type":"SaveDataset","name":"Save","parameters":{)"
        R"("file_path":")" + JsonEscapePath(save_dataset_csv_path.string()) +
        R"(","name":"saved_downstream"}},)"
        R"({"id":363,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":361,"end_node":362},{"start_node":362,"end_node":363}]})";

    cyxwiz::PipelineExecutor save_dataset_downstream_executor;
    Check(save_dataset_downstream_executor.ExecutePipeline(
              save_dataset_downstream_json),
          "SaveDataset should publish a dataset binding for downstream nodes: " +
              save_dataset_downstream_executor.GetLastError());
    auto saved_downstream = registry.GetArrowDataset("ds_select_363");
    Check(saved_downstream != nullptr,
          "SelectColumns should consume the SaveDataset output binding");
    auto saved_downstream_table = saved_downstream->GetArrowTable();
    Check(saved_downstream_table != nullptr,
          "downstream SelectColumns output table should exist");
    Check(saved_downstream_table->num_columns() == 1,
          "downstream SelectColumns should preserve selected schema");

    const std::string bad_save_dataset_format_json =
        R"({"nodes":[)"
        R"({"id":137,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":138,"type":"SaveDataset","name":"BadSave","parameters":{)"
        R"("file_path":"ignored.arrow","format":"arrow"}})"
        R"(],"links":[{"start_node":137,"end_node":138}]})";

    cyxwiz::PipelineExecutor bad_save_dataset_format_executor;
    Check(!bad_save_dataset_format_executor.ExecutePipeline(
              bad_save_dataset_format_json),
          "SaveDataset unsupported format should fail validation");
    Check(bad_save_dataset_format_executor.GetLastError().find(
              "SaveDataset format 'arrow' is not supported") !=
              std::string::npos,
          "SaveDataset bad format validation should be specific: " +
              bad_save_dataset_format_executor.GetLastError());

    const std::string json_save_dataset_format_json =
        R"({"nodes":[)"
        R"({"id":366,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":367,"type":"SaveDataset","name":"JsonSave","parameters":{)"
        R"("file_path":"ignored.json","format":"json"}})"
        R"(],"links":[{"start_node":366,"end_node":367}]})";

    cyxwiz::PipelineExecutor json_save_dataset_format_executor;
    Check(!json_save_dataset_format_executor.ExecutePipeline(
              json_save_dataset_format_json),
          "SaveDataset json format should fail validation until JSON export is real");
    Check(json_save_dataset_format_executor.GetLastError().find(
              "SaveDataset format 'json' is not supported") !=
              std::string::npos,
          "SaveDataset json format validation should be specific: " +
              json_save_dataset_format_executor.GetLastError());

    const std::string json_save_dataset_file_type_json =
        R"({"nodes":[)"
        R"({"id":602,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":603,"type":"SaveDataset","name":"JsonFileTypeSave","parameters":{)"
        R"("file_path":"ignored.json","file_type":"json"}})"
        R"(],"links":[{"start_node":602,"end_node":603}]})";

    cyxwiz::PipelineExecutor json_save_dataset_file_type_executor;
    Check(!json_save_dataset_file_type_executor.ExecutePipeline(
              json_save_dataset_file_type_json),
          "SaveDataset json file_type should fail validation until JSON export is real");
    Check(json_save_dataset_file_type_executor.GetLastError().find(
              "SaveDataset file_type 'json' is not supported") !=
              std::string::npos,
          "SaveDataset json file_type validation should be specific: " +
              json_save_dataset_file_type_executor.GetLastError());

    const std::string deploy_downstream_json =
        R"({"nodes":[)"
        R"({"id":368,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":369,"type":"DeployToNodeEditor","name":"Deploy","parameters":{)"
        R"("name":"deployed_downstream"}},)"
        R"({"id":370,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":"y"}})"
        R"(],"links":[{"start_node":368,"end_node":369},{"start_node":369,"end_node":370}]})";

    cyxwiz::PipelineExecutor deploy_downstream_executor;
    Check(deploy_downstream_executor.ExecutePipeline(deploy_downstream_json),
          "DeployToNodeEditor should publish a dataset binding for downstream nodes: " +
              deploy_downstream_executor.GetLastError());
    Check(deploy_downstream_executor.IsDeploymentReady(),
          "DeployToNodeEditor should still mark deployment ready");
    Check(deploy_downstream_executor.GetDeploymentDataset() == "deployed_downstream",
          "DeployToNodeEditor should preserve deployment dataset name");
    auto deployed_downstream = registry.GetArrowDataset("ds_select_370");
    Check(deployed_downstream != nullptr,
          "SelectColumns should consume the DeployToNodeEditor output binding");
    auto deployed_downstream_table = deployed_downstream->GetArrowTable();
    Check(deployed_downstream_table != nullptr,
          "downstream DeployToNodeEditor output table should exist");
    Check(deployed_downstream_table->schema()->GetFieldIndex("y") >= 0,
          "downstream SelectColumns should preserve selected deploy schema");

    const std::string export_json_json =
        R"({"nodes":[)"
        R"({"id":37,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":38,"type":"ExportJSON","name":"Export","parameters":{)"
        R"("file_path":")" + JsonEscapePath(export_json_path.string()) + R"("}})"
        R"(],"links":[{"start_node":37,"end_node":38}]})";

    cyxwiz::PipelineExecutor export_json_executor;
    Check(export_json_executor.ExecutePipeline(export_json_json),
          "ExportJSON should write a real JSON file: " +
              export_json_executor.GetLastError());
    Check(fs::exists(export_json_path),
          "ExportJSON should create the output file");
    std::ifstream exported_json(export_json_path);
    std::string exported_json_body((std::istreambuf_iterator<char>(exported_json)),
                                   std::istreambuf_iterator<char>());
    Check(exported_json_body.find("\"x\": 1") != std::string::npos,
          "ExportJSON should include numeric fields");
    Check(exported_json_body.find("\"y\": 30") != std::string::npos,
          "ExportJSON should include all input rows");

    const std::string export_sql_json =
        R"({"nodes":[)"
        R"({"id":681,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":682,"type":"ExportSQL","name":"ExportSQL","parameters":{)"
        R"("connection":"sqlite:///ignored.db"}})"
        R"(],"links":[{"start_node":681,"end_node":682}]})";

    cyxwiz::PipelineExecutor export_sql_executor;
    Check(!export_sql_executor.ExecutePipeline(export_sql_json),
          "ExportSQL should fail closed until database export is real");
    Check(export_sql_executor.GetLastError().find(
              "SQL database export is not implemented") != std::string::npos,
          "ExportSQL should use central fail-closed runtime support: " +
              export_sql_executor.GetLastError());

    const std::string dangling_link_json =
        R"({"nodes":[)"
        R"({"id":39,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":40,"type":"StandardScaler","name":"Scale","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[{"start_node":999,"end_node":40}]})";

    cyxwiz::PipelineExecutor dangling_link_executor;
    Check(!dangling_link_executor.ExecutePipeline(dangling_link_json),
          "dangling link start endpoint should fail parsing");
    Check(dangling_link_executor.GetLastError().find(
              "Link references missing start node id: 999") != std::string::npos,
          "dangling link parse error should keep the missing endpoint: " +
              dangling_link_executor.GetLastError());

    const std::string disconnected_json =
        R"({"nodes":[)"
        R"({"id":41,"type":"DataInput","name":"Left","parameters":{)"
        R"("source_type":"file","file_path":"left.csv","type":"csv"}},)"
        R"({"id":42,"type":"DataInput","name":"Right","parameters":{)"
        R"("source_type":"file","file_path":"right.csv","type":"csv"}})"
        R"(],"links":[]})";

    cyxwiz::PipelineExecutor disconnected_executor;
    Check(!disconnected_executor.ExecutePipeline(disconnected_json),
          "disconnected graph should fail validation");
    Check(disconnected_executor.GetLastError().find(
              "Pipeline contains disconnected nodes") != std::string::npos,
          "disconnected graph validation should be specific: " +
              disconnected_executor.GetLastError());

    const std::string cyclic_json =
        R"({"nodes":[)"
        R"({"id":200,"type":"StandardScaler","name":"ScaleA","parameters":{)"
        R"("columns":"x"}},)"
        R"({"id":201,"type":"StandardScaler","name":"ScaleB","parameters":{)"
        R"("columns":"x"}})"
        R"(],"links":[)"
        R"({"start_node":200,"end_node":201},)"
        R"({"start_node":201,"end_node":200})"
        R"(]})";

    cyxwiz::PipelineExecutor cyclic_executor;
    Check(!cyclic_executor.ExecutePipeline(cyclic_json),
          "cyclic graph should fail validation");
    Check(cyclic_executor.GetLastError().find(
              "Pipeline contains a cycle") != std::string::npos,
          "cycle validation should be specific: " +
              cyclic_executor.GetLastError());

    const std::string rename_columns_json =
        R"({"nodes":[)"
        R"({"id":43,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":44,"type":"RenameColumns","name":"Rename","parameters":{)"
        R"("mapping":"x:feature_x, y:target_y"}})"
        R"(],"links":[{"start_node":43,"end_node":44}]})";

    cyxwiz::PipelineExecutor rename_columns_executor;
    Check(rename_columns_executor.ExecutePipeline(rename_columns_json),
          "RenameColumns should rename Arrow schema fields: " +
              rename_columns_executor.GetLastError());
    auto renamed = registry.GetArrowDataset("ds_renamed_44");
    Check(renamed != nullptr, "RenameColumns output dataset is registered");
    auto renamed_table = renamed->GetArrowTable();
    Check(renamed_table != nullptr, "RenameColumns output table exists");
    Check(renamed_table->schema()->GetFieldIndex("feature_x") >= 0,
          "RenameColumns should expose renamed feature_x field");
    Check(renamed_table->schema()->GetFieldIndex("target_y") >= 0,
          "RenameColumns should expose renamed target_y field");
    Check(renamed_table->schema()->GetFieldIndex("x") < 0,
          "RenameColumns should remove old x field name");

    const std::string cell_extractor_json =
        R"({"nodes":[)"
        R"({"id":344,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":345,"type":"CellExtractor","name":"Extract","parameters":{)"
        R"("column":"y","row":"1"}})"
        R"(],"links":[{"start_node":344,"end_node":345}]})";

    cyxwiz::PipelineExecutor cell_extractor_executor;
    Check(cell_extractor_executor.ExecutePipeline(cell_extractor_json),
          "CellExtractor should extract the requested table cell: " +
              cell_extractor_executor.GetLastError());
    auto cell_value = registry.GetArrowDataset("ds_cell_345");
    Check(cell_value != nullptr, "CellExtractor output dataset is registered");
    auto cell_value_table = cell_value->GetArrowTable();
    Check(cell_value_table != nullptr, "CellExtractor output table exists");
    Check(ReadNumericValue(cell_value_table, "value", 0) == 20.0,
          "CellExtractor should return the requested row/column value");

    const std::string cell_updater_json =
        R"({"nodes":[)"
        R"({"id":346,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":347,"type":"CellUpdater","name":"Update","parameters":{)"
        R"("column":"y","row":"1","value":"99"}})"
        R"(],"links":[{"start_node":346,"end_node":347}]})";

    cyxwiz::PipelineExecutor cell_updater_executor;
    Check(cell_updater_executor.ExecutePipeline(cell_updater_json),
          "CellUpdater should update the requested table cell: " +
              cell_updater_executor.GetLastError());
    auto updated_cell = registry.GetArrowDataset("ds_cell_update_347");
    Check(updated_cell != nullptr, "CellUpdater output dataset is registered");
    auto updated_cell_table = updated_cell->GetArrowTable();
    Check(updated_cell_table != nullptr, "CellUpdater output table exists");
    Check(ReadNumericValue(updated_cell_table, "y", 1) == 99.0,
          "CellUpdater should write the requested row/column value");
    Check(ReadNumericValue(updated_cell_table, "y", 0) == 10.0,
          "CellUpdater should preserve other rows");

    const std::string missing_rename_mapping_json =
        R"({"nodes":[)"
        R"({"id":45,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":46,"type":"RenameColumns","name":"Rename","parameters":{}})"
        R"(],"links":[{"start_node":45,"end_node":46}]})";

    cyxwiz::PipelineExecutor missing_rename_mapping_executor;
    Check(!missing_rename_mapping_executor.ExecutePipeline(missing_rename_mapping_json),
          "RenameColumns missing mapping should fail validation");
    Check(missing_rename_mapping_executor.GetLastError().find(
              "missing required parameter 'mapping'") != std::string::npos,
          "RenameColumns missing mapping validation should be specific: " +
              missing_rename_mapping_executor.GetLastError());

    const std::string bad_rename_mapping_json =
        R"({"nodes":[)"
        R"({"id":47,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":48,"type":"RenameColumns","name":"Rename","parameters":{)"
        R"("mapping":"missing:renamed"}})"
        R"(],"links":[{"start_node":47,"end_node":48}]})";

    cyxwiz::PipelineExecutor bad_rename_mapping_executor;
    Check(!bad_rename_mapping_executor.ExecutePipeline(bad_rename_mapping_json),
          "RenameColumns unknown input column should fail execution");
    Check(bad_rename_mapping_executor.GetLastError().find(
              "input column 'missing' does not exist") != std::string::npos,
          "RenameColumns unknown input column error should be specific: " +
              bad_rename_mapping_executor.GetLastError());

    const std::string row_to_column_names_json =
        R"({"nodes":[)"
        R"({"id":49,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"false"}},)"
        R"({"id":50,"type":"RowToColumnNames","name":"Promote","parameters":{)"
        R"("row_index":"0"}})"
        R"(],"links":[{"start_node":49,"end_node":50}]})";

    cyxwiz::PipelineExecutor row_to_column_names_executor;
    Check(row_to_column_names_executor.ExecutePipeline(row_to_column_names_json),
          "RowToColumnNames should promote a data row to Arrow schema fields: " +
              row_to_column_names_executor.GetLastError());
    auto promoted = registry.GetArrowDataset("ds_newheaders_50");
    Check(promoted != nullptr, "RowToColumnNames output dataset is registered");
    auto promoted_table = promoted->GetArrowTable();
    Check(promoted_table != nullptr, "RowToColumnNames output table exists");
    Check(promoted_table->num_rows() == 3,
          "RowToColumnNames should remove the promoted header row");
    Check(promoted_table->schema()->GetFieldIndex("x") >= 0,
          "RowToColumnNames should expose promoted x field");
    Check(promoted_table->schema()->GetFieldIndex("y") >= 0,
          "RowToColumnNames should expose promoted y field");

    const std::string bad_row_index_json =
        R"({"nodes":[)"
        R"({"id":51,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":52,"type":"RowToColumnNames","name":"Promote","parameters":{)"
        R"("row_index":"-1"}})"
        R"(],"links":[{"start_node":51,"end_node":52}]})";

    cyxwiz::PipelineExecutor bad_row_index_executor;
    Check(!bad_row_index_executor.ExecutePipeline(bad_row_index_json),
          "RowToColumnNames bad row_index should fail validation");
    Check(bad_row_index_executor.GetLastError().find(
              "RowToColumnNames row_index must be an integer >= 0") !=
              std::string::npos,
          "RowToColumnNames bad row_index validation should be specific: " +
              bad_row_index_executor.GetLastError());

    const std::string table_cropper_json =
        R"({"nodes":[)"
        R"({"id":53,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":54,"type":"TableCropper","name":"Crop","parameters":{)"
        R"("start_row":"1","end_row":"3"}})"
        R"(],"links":[{"start_node":53,"end_node":54}]})";

    cyxwiz::PipelineExecutor table_cropper_executor;
    Check(table_cropper_executor.ExecutePipeline(table_cropper_json),
          "TableCropper should produce a bounded Arrow slice: " +
              table_cropper_executor.GetLastError());
    auto cropped = registry.GetArrowDataset("ds_cropped_54");
    Check(cropped != nullptr, "TableCropper output dataset is registered");
    auto cropped_table = cropped->GetArrowTable();
    Check(cropped_table != nullptr, "TableCropper output table exists");
    Check(cropped_table->num_rows() == 2,
          "TableCropper should crop to the requested row range");

    const std::string bad_crop_range_json =
        R"({"nodes":[)"
        R"({"id":55,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":56,"type":"TableCropper","name":"Crop","parameters":{)"
        R"("start_row":"2","end_row":"1"}})"
        R"(],"links":[{"start_node":55,"end_node":56}]})";

    cyxwiz::PipelineExecutor bad_crop_range_executor;
    Check(!bad_crop_range_executor.ExecutePipeline(bad_crop_range_json),
          "TableCropper invalid row range should fail validation");
    Check(bad_crop_range_executor.GetLastError().find(
              "end_row must be >= start_row") != std::string::npos,
          "TableCropper invalid row range error should be specific: " +
              bad_crop_range_executor.GetLastError());

    const std::string missing_math_formula_json =
        R"({"nodes":[)"
        R"({"id":57,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":58,"type":"MathFormula","name":"Formula","parameters":{)"
        R"("output_column":"sum_xy"}})"
        R"(],"links":[{"start_node":57,"end_node":58}]})";

    cyxwiz::PipelineExecutor missing_math_formula_executor;
    Check(!missing_math_formula_executor.ExecutePipeline(missing_math_formula_json),
          "MathFormula missing formula should fail validation");
    Check(missing_math_formula_executor.GetLastError().find(
              "missing required parameter 'formula'") != std::string::npos,
          "MathFormula missing formula validation should be specific: " +
              missing_math_formula_executor.GetLastError());

    const std::string math_formula_json =
        R"({"nodes":[)"
        R"({"id":59,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":60,"type":"MathFormula","name":"Formula","parameters":{)"
        R"("formula":"x + y","output_column":"sum_xy"}})"
        R"(],"links":[{"start_node":59,"end_node":60}]})";

    cyxwiz::PipelineExecutor math_formula_executor;
    Check(math_formula_executor.ExecutePipeline(math_formula_json),
          "MathFormula should execute when formula is supplied: " +
              math_formula_executor.GetLastError());
    auto math_result = registry.GetArrowDataset("ds_math_60");
    Check(math_result != nullptr, "MathFormula output dataset is registered");
    auto math_table = math_result->GetArrowTable();
    Check(math_table != nullptr, "MathFormula output table exists");
    Check(math_table->schema()->GetFieldIndex("sum_xy") >= 0,
          "MathFormula should expose the computed output column");

    const std::string quoted_math_formula_json =
        R"({"nodes":[)"
        R"({"id":85,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":86,"type":"MathFormula","name":"Formula","parameters":{)"
        R"("formula":"x + y","output_column":"sum\"xy"}})"
        R"(],"links":[{"start_node":85,"end_node":86}]})";

    cyxwiz::PipelineExecutor quoted_math_formula_executor;
    Check(quoted_math_formula_executor.ExecutePipeline(quoted_math_formula_json),
          "MathFormula should quote output column identifiers: " +
              quoted_math_formula_executor.GetLastError());
    auto quoted_math_result = registry.GetArrowDataset("ds_math_86");
    Check(quoted_math_result != nullptr,
          "MathFormula quoted output dataset is registered");
    auto quoted_math_table = quoted_math_result->GetArrowTable();
    Check(quoted_math_table != nullptr, "MathFormula quoted output table exists");
    Check(quoted_math_table->schema()->GetFieldIndex("sum\"xy") >= 0,
          "MathFormula should preserve quoted output column names");
    Check(ReadNumericValue(quoted_math_table, "sum\"xy", 0) == 11.0,
          "MathFormula quoted output column should contain computed values");

    const std::string unknown_formula_column_json =
        R"({"nodes":[)"
        R"({"id":127,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":128,"type":"MathFormula","name":"Formula","parameters":{)"
        R"("formula":"x + missing","output_column":"bad"}})"
        R"(],"links":[{"start_node":127,"end_node":128}]})";

    cyxwiz::PipelineExecutor unknown_formula_column_executor;
    Check(!unknown_formula_column_executor.ExecutePipeline(
              unknown_formula_column_json),
          "MathFormula should reject formulas with unknown columns");
    Check(unknown_formula_column_executor.GetLastError().find(
              "MathFormula: formula references unknown column 'missing'") !=
              std::string::npos,
          "MathFormula unknown column error should be specific: " +
              unknown_formula_column_executor.GetLastError());

    const std::string text_formula_column_json =
        R"({"nodes":[)"
        R"({"id":129,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":130,"type":"MathFormula","name":"Formula","parameters":{)"
        R"("formula":"phrase + 1","output_column":"bad"}})"
        R"(],"links":[{"start_node":129,"end_node":130}]})";

    cyxwiz::PipelineExecutor text_formula_column_executor;
    Check(!text_formula_column_executor.ExecutePipeline(text_formula_column_json),
          "MathFormula should reject formulas over text columns");
    Check(text_formula_column_executor.GetLastError().find(
              "MathFormula: formula column 'phrase' must be numeric") !=
              std::string::npos,
          "MathFormula text column error should be specific: " +
              text_formula_column_executor.GetLastError());

    const std::string raw_sql_formula_json =
        R"({"nodes":[)"
        R"({"id":131,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":132,"type":"MathFormula","name":"Formula","parameters":{)"
        R"("formula":"x + y; DROP TABLE temp","output_column":"bad"}})"
        R"(],"links":[{"start_node":131,"end_node":132}]})";

    cyxwiz::PipelineExecutor raw_sql_formula_executor;
    Check(!raw_sql_formula_executor.ExecutePipeline(raw_sql_formula_json),
          "MathFormula should reject raw SQL formula tokens");
    Check(raw_sql_formula_executor.GetLastError().find(
              "MathFormula: formula contains unsupported token ';'") !=
              std::string::npos,
          "MathFormula raw SQL token error should be specific: " +
              raw_sql_formula_executor.GetLastError());

    const std::string unpivot_json =
        R"({"nodes":[)"
        R"({"id":581,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":582,"type":"Unpivot","name":"Melt","parameters":{)"
        R"("id_columns":"x","variable_name":"metric","value_name":"reading"}})"
        R"(],"links":[{"start_node":581,"end_node":582}]})";

    cyxwiz::PipelineExecutor unpivot_executor;
    Check(unpivot_executor.ExecutePipeline(unpivot_json),
          "Unpivot should melt value columns into long rows: " +
              unpivot_executor.GetLastError());
    auto unpivoted = registry.GetArrowDataset("ds_unpivot_582");
    Check(unpivoted != nullptr, "Unpivot output dataset is registered");
    auto unpivoted_table = unpivoted->GetArrowTable();
    Check(unpivoted_table != nullptr, "Unpivot output table exists");
    Check(unpivoted_table->num_rows() == 3,
          "Unpivot should emit one row per input row and value column");
    Check(unpivoted_table->schema()->GetFieldIndex("metric") >= 0,
          "Unpivot should expose requested variable column");
    Check(unpivoted_table->schema()->GetFieldIndex("reading") >= 0,
          "Unpivot should expose requested value column");
    Check(ReadStringValue(unpivoted_table, "metric", 0) == "y",
          "Unpivot should name the melted source column");
    Check(ReadStringValue(unpivoted_table, "reading", 2) == "30",
          "Unpivot should preserve value cells as strings");

    const std::string rule_engine_json =
        R"({"nodes":[)"
        R"({"id":61,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":62,"type":"RuleEngine","name":"Rules","parameters":{)"
        R"("rules":"x > 1 => 'high'","default_value":"'low'","output_column":"bucket"}})"
        R"(],"links":[{"start_node":61,"end_node":62}]})";

    cyxwiz::PipelineExecutor rule_engine_executor;
    Check(rule_engine_executor.ExecutePipeline(rule_engine_json),
          "RuleEngine should apply CASE-style rules: " +
              rule_engine_executor.GetLastError());
    auto rule_result = registry.GetArrowDataset("ds_ruleengine_62");
    Check(rule_result != nullptr, "RuleEngine output dataset is registered");
    auto rule_table = rule_result->GetArrowTable();
    Check(rule_table != nullptr, "RuleEngine output table exists");
    Check(ReadStringValue(rule_table, "bucket", 0) == "low",
          "RuleEngine should emit default value for non-matching rows");
    Check(ReadStringValue(rule_table, "bucket", 2) == "high",
          "RuleEngine should emit matching rule values");

    const std::string unit_converter_json =
        R"({"nodes":[)"
        R"({"id":641,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":642,"type":"UnitConverter","name":"Convert","parameters":{)"
        R"("category":"length","from_unit":"m","to_unit":"ft"}})"
        R"(],"links":[{"start_node":641,"end_node":642}]})";

    cyxwiz::PipelineExecutor unit_converter_executor;
    Check(unit_converter_executor.ExecutePipeline(unit_converter_json),
          "UnitConverter should convert numeric table columns: " +
              unit_converter_executor.GetLastError());
    auto converted_units = registry.GetArrowDataset("ds_unitconverter_642");
    Check(converted_units != nullptr,
          "UnitConverter output dataset is registered");
    auto converted_units_table = converted_units->GetArrowTable();
    Check(converted_units_table != nullptr, "UnitConverter output table exists");
    Check(std::fabs(ReadNumericValue(converted_units_table, "x", 0) - 1.0 / 0.3048) < 1e-12,
          "UnitConverter should convert meters to feet exactly (1 ft = 0.3048 m)");

    // Temperatures go through Celsius with the defining constants, as the
    // Utilities window: x = 1 degC is 33.8 degF.
    const std::string temperature_json =
        R"({"nodes":[)"
        R"({"id":643,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":644,"type":"UnitConverter","name":"Convert","parameters":{)"
        R"("category":"temperature","from_unit":"celsius","to_unit":"fahrenheit"}})"
        R"(],"links":[{"start_node":643,"end_node":644}]})";
    cyxwiz::PipelineExecutor temperature_executor;
    Check(temperature_executor.ExecutePipeline(temperature_json),
          "UnitConverter should convert temperatures: " + temperature_executor.GetLastError());
    auto converted_temperature = registry.GetArrowDataset("ds_unitconverter_644");
    Check(converted_temperature != nullptr && converted_temperature->GetArrowTable() != nullptr,
          "UnitConverter temperature output table exists");
    if (converted_temperature != nullptr && converted_temperature->GetArrowTable() != nullptr)
        Check(std::fabs(ReadNumericValue(converted_temperature->GetArrowTable(), "x", 0) - 33.8) < 1e-12,
              "UnitConverter should convert 1 degC to 33.8 degF");

    const std::string calculator_json =
        R"({"nodes":[)"
        R"({"id":645,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":646,"type":"CalculatorNode","name":"Calc","parameters":{)"
        R"("expression":"2 + 3 * 4","precision":"2"}})"
        R"(],"links":[{"start_node":645,"end_node":646}]})";

    cyxwiz::PipelineExecutor calculator_executor;
    Check(calculator_executor.ExecutePipeline(calculator_json),
          "CalculatorNode should evaluate arithmetic expressions: " +
              calculator_executor.GetLastError());
    auto calculator_result = registry.GetArrowDataset("ds_calculator_646");
    Check(calculator_result != nullptr,
          "CalculatorNode output dataset is registered");
    auto calculator_table = calculator_result->GetArrowTable();
    Check(calculator_table != nullptr, "CalculatorNode output table exists");
    Check(ReadNumericValue(calculator_table, "result", 0) == 14.0,
          "CalculatorNode should respect arithmetic precedence");

    const std::string json_path_json =
        R"({"nodes":[)"
        R"({"id":651,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(json_payload_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":652,"type":"JSONPathExtractor","name":"Extract","parameters":{)"
        R"("path":"$.user.name","json_column":"payload"}})"
        R"(],"links":[{"start_node":651,"end_node":652}]})";

    cyxwiz::PipelineExecutor json_path_executor;
    Check(json_path_executor.ExecutePipeline(json_path_json),
          "JSONPathExtractor should extract simple object paths: " +
              json_path_executor.GetLastError());
    auto json_path_result = registry.GetArrowDataset("ds_jsonpath_652");
    Check(json_path_result != nullptr,
          "JSONPathExtractor output dataset is registered");
    auto json_path_table = json_path_result->GetArrowTable();
    Check(json_path_table != nullptr, "JSONPathExtractor output table exists");
    Check(ReadStringValue(json_path_table, "value", 0) == "Ada",
          "JSONPathExtractor should extract first row value");
    Check(ReadStringValue(json_path_table, "value", 1) == "Grace",
          "JSONPathExtractor should extract second row value");

    // Array items by [n], as Tools > Utilities > JSON; a row without one is empty.
    std::string json_index_json = json_path_json;
    json_index_json.replace(json_index_json.find("$.user.name"), 11, "user.langs[1]");
    cyxwiz::PipelineExecutor json_index_executor;
    Check(json_index_executor.ExecutePipeline(json_index_json),
          "JSONPathExtractor should read an array item: " + json_index_executor.GetLastError());
    auto json_index_table = registry.GetArrowDataset("ds_jsonpath_652")->GetArrowTable();
    Check(ReadStringValue(json_index_table, "value", 0) == "Lisp", "JSONPathExtractor reads user.langs[1]");
    Check(json_index_table->column(0)->null_count() == 1, "a row without langs[1] gives an empty cell");

    const std::string regex_tester_json =
        R"({"nodes":[)"
        R"({"id":661,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":662,"type":"RegexTester","name":"Regex","parameters":{)"
        R"json("pattern":"(tea) (cup)","text_column":"phrase"}})json"
        R"(],"links":[{"start_node":661,"end_node":662}]})";

    cyxwiz::PipelineExecutor regex_tester_executor;
    Check(regex_tester_executor.ExecutePipeline(regex_tester_json),
          "RegexTester should evaluate regex matches: " +
              regex_tester_executor.GetLastError());
    auto regex_result = registry.GetArrowDataset("ds_regextester_662");
    Check(regex_result != nullptr, "RegexTester output dataset is registered");
    auto regex_table = regex_result->GetArrowTable();
    Check(regex_table != nullptr, "RegexTester output table exists");
    Check(ReadStringValue(regex_table, "match", 0) == "tea cup",
          "RegexTester should emit matched text");
    Check(ReadStringValue(regex_table, "groups", 0).find("tea") !=
              std::string::npos,
          "RegexTester should serialize capture groups");

    const std::string data_profiler_json =
        R"({"nodes":[)"
        R"({"id":671,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":672,"type":"DataProfiler","name":"Profile","parameters":{}})"
        R"(],"links":[{"start_node":671,"end_node":672}]})";

    cyxwiz::PipelineExecutor data_profiler_executor;
    Check(data_profiler_executor.ExecutePipeline(data_profiler_json),
          "DataProfiler should emit a profile dataset: " +
              data_profiler_executor.GetLastError());
    auto profile_result = registry.GetArrowDataset("ds_dataprofiler_672");
    Check(profile_result != nullptr,
          "DataProfiler output dataset is registered");
    auto profile_table = profile_result->GetArrowTable();
    Check(profile_table != nullptr, "DataProfiler output table exists");
    Check(profile_table->num_rows() == 2,
          "DataProfiler should emit one row per input column");
    Check(ReadStringValue(profile_table, "column", 0) == "x",
          "DataProfiler should report source column names");
    Check(ReadNumericValue(profile_table, "row_count", 0) == 3.0,
          "DataProfiler should report input row count");
    Check(ReadNumericValue(profile_table, "null_count", 0) == 0.0,
          "DataProfiler should report null counts");

    const std::string regression_metrics_json =
        R"({"nodes":[)"
        R"({"id":856,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":857,"type":"RegressionMetricsNode","name":"Metrics","parameters":{)"
        R"("actual_col":"y","predicted_col":"x","metrics":"mae,mse,rmse,r2,count"}})"
        R"(],"links":[{"start_node":856,"end_node":857}]})";

    cyxwiz::PipelineExecutor regression_metrics_executor;
    Check(regression_metrics_executor.ExecutePipeline(regression_metrics_json),
          "RegressionMetricsNode should compute real numeric metrics: " +
              regression_metrics_executor.GetLastError());
    auto regression_metrics =
        registry.GetArrowDataset("ds_regression_metrics_857");
    Check(regression_metrics != nullptr,
          "RegressionMetricsNode output dataset is registered");
    auto regression_metrics_table = regression_metrics->GetArrowTable();
    Check(regression_metrics_table != nullptr,
          "RegressionMetricsNode output table exists");
    Check(regression_metrics_table->num_rows() == 5,
          "RegressionMetricsNode should emit requested metric rows");
    Check(ReadStringValue(regression_metrics_table, "metric", 0) == "mae",
          "RegressionMetricsNode should preserve requested metric order");
    Check(std::fabs(ReadNumericValue(regression_metrics_table, "value", 0) - 18.0) <
              0.001,
          "RegressionMetricsNode should compute MAE");
    Check(std::fabs(ReadNumericValue(regression_metrics_table, "value", 1) - 378.0) <
              0.001,
          "RegressionMetricsNode should compute MSE");
    Check(std::fabs(ReadNumericValue(regression_metrics_table, "value", 4) - 3.0) <
              0.001,
          "RegressionMetricsNode should report valid pair count");

    const std::string bad_regression_metrics_json =
        R"({"nodes":[)"
        R"({"id":858,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":859,"type":"RegressionMetricsNode","name":"BadMetrics","parameters":{)"
        R"("actual_col":"phrase","predicted_col":"phrase"}})"
        R"(],"links":[{"start_node":858,"end_node":859}]})";

    cyxwiz::PipelineExecutor bad_regression_metrics_executor;
    Check(!bad_regression_metrics_executor.ExecutePipeline(
              bad_regression_metrics_json),
          "RegressionMetricsNode should reject non-numeric metric columns");
    Check(bad_regression_metrics_executor.GetLastError().find(
              "RegressionMetricsNode: column 'phrase' must be numeric") !=
              std::string::npos,
          "RegressionMetricsNode non-numeric error should be specific: " +
              bad_regression_metrics_executor.GetLastError());

    const std::string classification_metrics_json =
        R"({"nodes":[)"
        R"({"id":854,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":855,"type":"ClassificationMetricsNode","name":"ClassMetrics","parameters":{)"
        R"("actual_col":"x","predicted_col":"y","metrics":"accuracy,precision,recall,f1,weighted_f1,count"}})"
        R"(],"links":[{"start_node":854,"end_node":855}]})";

    cyxwiz::PipelineExecutor classification_metrics_executor;
    Check(classification_metrics_executor.ExecutePipeline(classification_metrics_json),
          "ClassificationMetricsNode should compute classification metrics: " +
              classification_metrics_executor.GetLastError());
    auto classification_metrics =
        registry.GetArrowDataset("ds_classification_metrics_855");
    Check(classification_metrics != nullptr,
          "ClassificationMetricsNode output dataset is registered");
    auto classification_metrics_table = classification_metrics->GetArrowTable();
    Check(classification_metrics_table != nullptr,
          "ClassificationMetricsNode output table exists");
    Check(classification_metrics_table->num_rows() == 6,
          "ClassificationMetricsNode should emit requested metric rows");
    Check(ReadStringValue(classification_metrics_table, "metric", 0) == "accuracy",
          "ClassificationMetricsNode should preserve requested metric order");
    Check(std::fabs(ReadNumericValue(classification_metrics_table, "value", 0) -
                    0.0) < 0.001,
          "ClassificationMetricsNode should compute accuracy");
    Check(std::fabs(ReadNumericValue(classification_metrics_table, "value", 3) -
                    0.0) < 0.001,
          "ClassificationMetricsNode should compute macro F1");
    Check(std::fabs(ReadNumericValue(classification_metrics_table, "value", 5) -
                    3.0) < 0.001,
          "ClassificationMetricsNode should report valid pair count");

    const std::string bad_classification_metrics_json =
        R"({"nodes":[)"
        R"({"id":852,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":853,"type":"ClassificationMetricsNode","name":"BadClassMetrics","parameters":{)"
        R"("actual_col":"missing","predicted_col":"y"}})"
        R"(],"links":[{"start_node":852,"end_node":853}]})";

    cyxwiz::PipelineExecutor bad_classification_metrics_executor;
    Check(!bad_classification_metrics_executor.ExecutePipeline(
              bad_classification_metrics_json),
          "ClassificationMetricsNode should reject missing label columns");
    Check(bad_classification_metrics_executor.GetLastError().find(
              "ClassificationMetricsNode: column 'missing' not found") !=
              std::string::npos,
          "ClassificationMetricsNode missing-column error should be specific: " +
              bad_classification_metrics_executor.GetLastError());

    const std::string perfect_classification_metrics_json =
        R"({"nodes":[)"
        R"({"id":850,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(class_metrics_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":851,"type":"ClassificationMetricsNode","name":"PerfectClassMetrics","parameters":{)"
        R"("actual_col":"actual","predicted_col":"perfect","metrics":"accuracy,precision,recall,f1,weighted_f1,count,class_count"}})"
        R"(],"links":[{"start_node":850,"end_node":851}]})";

    cyxwiz::PipelineExecutor perfect_classification_metrics_executor;
    Check(perfect_classification_metrics_executor.ExecutePipeline(
              perfect_classification_metrics_json),
          "ClassificationMetricsNode should compute all-correct metrics: " +
              perfect_classification_metrics_executor.GetLastError());
    auto perfect_classification_metrics =
        registry.GetArrowDataset("ds_classification_metrics_851");
    Check(perfect_classification_metrics != nullptr,
          "ClassificationMetricsNode all-correct output dataset is registered");
    auto perfect_classification_metrics_table =
        perfect_classification_metrics->GetArrowTable();
    Check(perfect_classification_metrics_table != nullptr,
          "ClassificationMetricsNode all-correct output table exists");
    Check(std::fabs(ReadNumericValue(perfect_classification_metrics_table,
                                     "value", 0) -
                    1.0) < 0.001,
          "ClassificationMetricsNode should compute perfect accuracy");
    Check(std::fabs(ReadNumericValue(perfect_classification_metrics_table,
                                     "value", 3) -
                    1.0) < 0.001,
          "ClassificationMetricsNode should compute perfect macro F1");
    Check(std::fabs(ReadNumericValue(perfect_classification_metrics_table,
                                     "value", 6) -
                    3.0) < 0.001,
          "ClassificationMetricsNode should report class count");

    const std::string mixed_classification_metrics_json =
        R"({"nodes":[)"
        R"({"id":848,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(class_metrics_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":849,"type":"ClassificationMetricsNode","name":"MixedClassMetrics","parameters":{)"
        R"("actual_col":"actual","predicted_col":"predicted","metrics":"accuracy,precision,recall,f1,weighted_f1,count,class_count"}})"
        R"(],"links":[{"start_node":848,"end_node":849}]})";

    cyxwiz::PipelineExecutor mixed_classification_metrics_executor;
    Check(mixed_classification_metrics_executor.ExecutePipeline(
              mixed_classification_metrics_json),
          "ClassificationMetricsNode should compute mixed multiclass metrics: " +
              mixed_classification_metrics_executor.GetLastError());
    auto mixed_classification_metrics =
        registry.GetArrowDataset("ds_classification_metrics_849");
    Check(mixed_classification_metrics != nullptr,
          "ClassificationMetricsNode mixed output dataset is registered");
    auto mixed_classification_metrics_table =
        mixed_classification_metrics->GetArrowTable();
    Check(mixed_classification_metrics_table != nullptr,
          "ClassificationMetricsNode mixed output table exists");
    Check(std::fabs(ReadNumericValue(mixed_classification_metrics_table,
                                     "value", 0) -
                    0.5) < 0.001,
          "ClassificationMetricsNode should compute mixed accuracy");
    Check(std::fabs(ReadNumericValue(mixed_classification_metrics_table,
                                     "value", 1) -
                    0.3333333) < 0.001,
          "ClassificationMetricsNode should compute mixed macro precision");
    Check(std::fabs(ReadNumericValue(mixed_classification_metrics_table,
                                     "value", 2) -
                    0.5) < 0.001,
          "ClassificationMetricsNode should compute mixed macro recall");
    Check(std::fabs(ReadNumericValue(mixed_classification_metrics_table,
                                     "value", 3) -
                    0.3888889) < 0.001,
          "ClassificationMetricsNode should compute mixed macro F1");
    Check(std::fabs(ReadNumericValue(mixed_classification_metrics_table,
                                     "value", 4) -
                    0.4166667) < 0.001,
          "ClassificationMetricsNode should compute mixed weighted F1");

    const std::string unsupported_classification_metric_json =
        R"({"nodes":[)"
        R"({"id":846,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(class_metrics_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":847,"type":"ClassificationMetricsNode","name":"BadMetric","parameters":{)"
        R"("actual_col":"actual","predicted_col":"predicted","metrics":"accuracy,top_k"}})"
        R"(],"links":[{"start_node":846,"end_node":847}]})";

    cyxwiz::PipelineExecutor unsupported_classification_metric_executor;
    Check(!unsupported_classification_metric_executor.ExecutePipeline(
              unsupported_classification_metric_json),
          "ClassificationMetricsNode should reject unsupported metrics");
    Check(unsupported_classification_metric_executor.GetLastError().find(
              "ClassificationMetricsNode: unsupported metric 'top_k'") !=
              std::string::npos,
          "ClassificationMetricsNode unsupported metric error should be specific: " +
              unsupported_classification_metric_executor.GetLastError());

    const std::string empty_classification_metrics_json =
        R"({"nodes":[)"
        R"({"id":844,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(class_metrics_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":845,"type":"ClassificationMetricsNode","name":"NoValidPairs","parameters":{)"
        R"("actual_col":"nullable","predicted_col":"nullable"}})"
        R"(],"links":[{"start_node":844,"end_node":845}]})";

    cyxwiz::PipelineExecutor empty_classification_metrics_executor;
    Check(!empty_classification_metrics_executor.ExecutePipeline(
              empty_classification_metrics_json),
          "ClassificationMetricsNode should reject inputs with no valid pairs");
    Check(empty_classification_metrics_executor.GetLastError().find(
              "ClassificationMetricsNode: no non-null actual/predicted pairs") !=
              std::string::npos,
          "ClassificationMetricsNode empty-pair error should be specific: " +
              empty_classification_metrics_executor.GetLastError());

    // Test Evaluation (TOFIX157): a test's per-row table through a Data Input
    // (a kept test) gives the Test Results panel's figures on four outputs.
    {
        const fs::path rows_path = fs::temp_directory_path() / "cyxwiz_kept_rows_test.csv";
        {
            std::ofstream csv(rows_path, std::ios::binary | std::ios::trunc);
            csv << "row_id,true_class,predicted_class,confidence\n"
                << "106,1,0,0.91\n6,3,1,0.40\n30,2,2,0.99\n37,3,3,0.98\n";
        }
        const std::string evaluation_json =
            R"({"nodes":[)"
            R"({"id":870,"type":"DataInput","name":"Kept test","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(rows_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":871,"type":"TestEvaluationNode","name":"Test Evaluation","parameters":{"worst_rows":"20"}})"
            R"(],"links":[{"start_node":870,"end_node":871}]})";
        cyxwiz::PipelineExecutor evaluation_executor;
        Check(evaluation_executor.ExecutePipeline(evaluation_json),
              "TestEvaluationNode should read a kept test: " + evaluation_executor.GetLastError());
        const auto metrics = registry.GetArrowDataset("ds_test_evaluation_871");
        const auto worst = registry.GetArrowDataset("ds_test_evaluation_871_pin3");
        Check(metrics && worst && registry.GetArrowDataset("ds_test_evaluation_871_pin1") &&
                  registry.GetArrowDataset("ds_test_evaluation_871_pin2"),
              "TestEvaluationNode registers its four outputs");
        if (metrics && worst) {
            Check(ReadStringValue(metrics->GetArrowTable(), "metric", 0) == "accuracy" &&
                      std::fabs(ReadNumericValue(metrics->GetArrowTable(), "value", 0) - 0.5) < 1e-6,
                  "TestEvaluationNode accuracy: 2 of 4");
            Check(worst->GetArrowTable()->num_rows() == 2 &&
                      std::fabs(ReadNumericValue(worst->GetArrowTable(), "dataset_row", 0) - 107.0) < 1e-9 &&
                      std::fabs(ReadNumericValue(worst->GetArrowTable(), "dataset_row", 1) - 7.0) < 1e-9,
                  "TestEvaluationNode worst rows: most confident first, dataset rows counted from 1");
        }
        const std::string not_a_test_json =
            R"({"nodes":[)"
            R"({"id":872,"type":"DataInput","name":"Input","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":873,"type":"TestEvaluationNode","name":"Test Evaluation","parameters":{}})"
            R"(],"links":[{"start_node":872,"end_node":873}]})";
        cyxwiz::PipelineExecutor not_a_test_executor;
        Check(!not_a_test_executor.ExecutePipeline(not_a_test_json) &&
                  not_a_test_executor.GetLastError().find("not a test's predictions") != std::string::npos,
              "TestEvaluationNode refuses a table that is not a test's: " + not_a_test_executor.GetLastError());
        const std::string bad_worst_rows_json =
            R"({"nodes":[)"
            R"({"id":874,"type":"DataInput","name":"Kept test","parameters":{)"
            R"("source_type":"file","file_path":")" + JsonEscapePath(rows_path.string()) +
            R"(","type":"csv","has_header":"true"}},)"
            R"({"id":875,"type":"TestEvaluationNode","name":"Test Evaluation","parameters":{"worst_rows":"0"}})"
            R"(],"links":[{"start_node":874,"end_node":875}]})";
        cyxwiz::PipelineExecutor bad_worst_rows_executor;
        Check(!bad_worst_rows_executor.ExecutePipeline(bad_worst_rows_json) &&
                  bad_worst_rows_executor.GetLastError().find("worst_rows") != std::string::npos,
              "TestEvaluationNode worst_rows 0 fails validation: " + bad_worst_rows_executor.GetLastError());
        fs::remove(rows_path);
    }

    const std::string confusion_matrix_json =
        R"({"nodes":[)"
        R"({"id":860,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":861,"type":"ConfusionMatrixNode","name":"Matrix","parameters":{)"
        R"("actual_col":"x","predicted_col":"y","normalize":"all"}})"
        R"(],"links":[{"start_node":860,"end_node":861}]})";

    cyxwiz::PipelineExecutor confusion_matrix_executor;
    Check(confusion_matrix_executor.ExecutePipeline(confusion_matrix_json),
          "ConfusionMatrixNode should compute real label counts: " +
              confusion_matrix_executor.GetLastError());
    auto confusion_matrix =
        registry.GetArrowDataset("ds_confusion_matrix_861");
    Check(confusion_matrix != nullptr,
          "ConfusionMatrixNode output dataset is registered");
    auto confusion_matrix_table = confusion_matrix->GetArrowTable();
    Check(confusion_matrix_table != nullptr,
          "ConfusionMatrixNode output table exists");
    Check(confusion_matrix_table->num_rows() == 3,
          "ConfusionMatrixNode should emit one row per observed pair");
    Check(ReadNumericValue(confusion_matrix_table, "count", 0) == 1.0,
          "ConfusionMatrixNode should count observed label pairs");
    Check(std::fabs(ReadNumericValue(confusion_matrix_table, "value", 0) -
                    (1.0 / 3.0)) < 0.001,
          "ConfusionMatrixNode should normalize by all valid pairs");

    const std::string bad_confusion_matrix_json =
        R"({"nodes":[)"
        R"({"id":862,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":863,"type":"ConfusionMatrixNode","name":"BadMatrix","parameters":{)"
        R"("actual_col":"missing","predicted_col":"y"}})"
        R"(],"links":[{"start_node":862,"end_node":863}]})";

    cyxwiz::PipelineExecutor bad_confusion_matrix_executor;
    Check(!bad_confusion_matrix_executor.ExecutePipeline(
              bad_confusion_matrix_json),
          "ConfusionMatrixNode should reject missing label columns");
    Check(bad_confusion_matrix_executor.GetLastError().find(
              "ConfusionMatrixNode: column 'missing' not found") !=
              std::string::npos,
          "ConfusionMatrixNode missing-column error should be specific: " +
              bad_confusion_matrix_executor.GetLastError());

    const std::string roc_curve_json =
        R"({"nodes":[)"
        R"({"id":864,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(roc_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":865,"type":"ROCCurveNode","name":"ROC","parameters":{)"
        R"("actual_col":"actual","score_col":"score","positive_label":"1"}})"
        R"(],"links":[{"start_node":864,"end_node":865}]})";

    cyxwiz::PipelineExecutor roc_curve_executor;
    Check(roc_curve_executor.ExecutePipeline(roc_curve_json),
          "ROCCurveNode should compute real ROC points: " +
              roc_curve_executor.GetLastError());
    auto roc_curve = registry.GetArrowDataset("ds_roc_curve_865");
    Check(roc_curve != nullptr, "ROCCurveNode output dataset is registered");
    auto roc_curve_table = roc_curve->GetArrowTable();
    Check(roc_curve_table != nullptr, "ROCCurveNode output table exists");
    Check(roc_curve_table->num_rows() == 4,
          "ROCCurveNode should emit one row per distinct threshold");
    Check(std::fabs(ReadNumericValue(roc_curve_table, "threshold", 0) - 0.8) <
              0.001,
          "ROCCurveNode should process thresholds from high to low");
    Check(std::fabs(ReadNumericValue(roc_curve_table, "tpr", 0) - 0.5) <
              0.001,
          "ROCCurveNode should compute true-positive rate");
    Check(std::fabs(ReadNumericValue(roc_curve_table, "fpr", 0) - 0.0) <
              0.001,
          "ROCCurveNode should compute false-positive rate");
    Check(std::fabs(ReadNumericValue(roc_curve_table, "auc", 0) - 1.0) <
              0.001,
          "ROCCurveNode should compute AUC");

    const std::string bad_roc_curve_json =
        R"({"nodes":[)"
        R"({"id":866,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(roc_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":867,"type":"ROCCurveNode","name":"BadROC","parameters":{)"
        R"("actual_col":"actual","score_col":"missing"}})"
        R"(],"links":[{"start_node":866,"end_node":867}]})";

    cyxwiz::PipelineExecutor bad_roc_curve_executor;
    Check(!bad_roc_curve_executor.ExecutePipeline(bad_roc_curve_json),
          "ROCCurveNode should reject missing score columns");
    Check(bad_roc_curve_executor.GetLastError().find(
              "ROCCurveNode: column 'missing' not found") != std::string::npos,
          "ROCCurveNode missing-score error should be specific: " +
              bad_roc_curve_executor.GetLastError());

    const std::string pr_curve_json =
        R"({"nodes":[)"
        R"({"id":868,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(roc_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":869,"type":"PRCurveNode","name":"PR","parameters":{)"
        R"("actual_col":"actual","score_col":"score","positive_label":"1"}})"
        R"(],"links":[{"start_node":868,"end_node":869}]})";

    cyxwiz::PipelineExecutor pr_curve_executor;
    Check(pr_curve_executor.ExecutePipeline(pr_curve_json),
          "PRCurveNode should compute real precision-recall points: " +
              pr_curve_executor.GetLastError());
    auto pr_curve = registry.GetArrowDataset("ds_pr_curve_869");
    Check(pr_curve != nullptr, "PRCurveNode output dataset is registered");
    auto pr_curve_table = pr_curve->GetArrowTable();
    Check(pr_curve_table != nullptr, "PRCurveNode output table exists");
    Check(pr_curve_table->num_rows() == 4,
          "PRCurveNode should emit one row per distinct threshold");
    Check(std::fabs(ReadNumericValue(pr_curve_table, "threshold", 0) - 0.8) <
              0.001,
          "PRCurveNode should process thresholds from high to low");
    Check(std::fabs(ReadNumericValue(pr_curve_table, "precision", 0) - 1.0) <
              0.001,
          "PRCurveNode should compute precision");
    Check(std::fabs(ReadNumericValue(pr_curve_table, "recall", 0) - 0.5) <
              0.001,
          "PRCurveNode should compute recall");
    Check(std::fabs(ReadNumericValue(pr_curve_table, "average_precision", 0) - 1.0) <
              0.001,
          "PRCurveNode should compute average precision");

    const std::string bad_pr_curve_json =
        R"({"nodes":[)"
        R"({"id":870,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(roc_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":871,"type":"PRCurveNode","name":"BadPR","parameters":{)"
        R"("actual_col":"actual","score_col":"missing"}})"
        R"(],"links":[{"start_node":870,"end_node":871}]})";

    cyxwiz::PipelineExecutor bad_pr_curve_executor;
    Check(!bad_pr_curve_executor.ExecutePipeline(bad_pr_curve_json),
          "PRCurveNode should reject missing score columns");
    Check(bad_pr_curve_executor.GetLastError().find(
              "PRCurveNode: column 'missing' not found") != std::string::npos,
          "PRCurveNode missing-score error should be specific: " +
              bad_pr_curve_executor.GetLastError());

    const std::string data_validator_json =
        R"({"nodes":[)"
        R"({"id":872,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(duplicates_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":873,"type":"DataValidator","name":"Validate","parameters":{)"
        R"("required_columns":"x,y,missing","unique_columns":"x"}})"
        R"(],"links":[{"start_node":872,"end_node":873}]})";

    cyxwiz::PipelineExecutor data_validator_executor;
    Check(data_validator_executor.ExecutePipeline(data_validator_json),
          "DataValidator should emit a real validation issue report: " +
              data_validator_executor.GetLastError());
    auto validation_issues =
        registry.GetArrowDataset("ds_datavalidator_873");
    Check(validation_issues != nullptr,
          "DataValidator output dataset is registered");
    auto validation_issues_table = validation_issues->GetArrowTable();
    Check(validation_issues_table != nullptr,
          "DataValidator output table exists");
    Check(validation_issues_table->num_rows() == 2,
          "DataValidator should report missing required and duplicate issues");
    Check(ReadStringValue(validation_issues_table, "rule", 0) ==
              "required_column",
          "DataValidator should report missing required column rule");
    Check(ReadStringValue(validation_issues_table, "column", 0) == "missing",
          "DataValidator should report missing required column name");
    Check(ReadStringValue(validation_issues_table, "rule", 1) == "unique",
          "DataValidator should report duplicate uniqueness rule");

    const std::string unsupported_data_validator_json =
        R"({"nodes":[)"
        R"({"id":874,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":875,"type":"DataValidator","name":"UnsupportedValidate","parameters":{)"
        R"("column_types":"{\"x\":\"number\"}"}})"
        R"(],"links":[{"start_node":874,"end_node":875}]})";

    cyxwiz::PipelineExecutor unsupported_data_validator_executor;
    Check(!unsupported_data_validator_executor.ExecutePipeline(
              unsupported_data_validator_json),
          "DataValidator should reject unsupported rule families");
    Check(unsupported_data_validator_executor.GetLastError().find(
              "DataValidator: parameter 'column_types' is not supported") !=
              std::string::npos,
          "DataValidator unsupported parameter error should be specific: " +
              unsupported_data_validator_executor.GetLastError());

    const std::string sample_rows_json =
        R"({"nodes":[)"
        R"({"id":876,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":877,"type":"SampleRows","name":"Sample","parameters":{)"
        R"("n":"2","random_state":"42"}})"
        R"(],"links":[{"start_node":876,"end_node":877}]})";

    cyxwiz::PipelineExecutor sample_rows_executor;
    Check(sample_rows_executor.ExecutePipeline(sample_rows_json),
          "SampleRows should emit a deterministic head sample: " +
              sample_rows_executor.GetLastError());
    auto sampled_rows = registry.GetArrowDataset("ds_samplerows_877");
    Check(sampled_rows != nullptr, "SampleRows output dataset is registered");
    auto sampled_rows_table = sampled_rows->GetArrowTable();
    Check(sampled_rows_table != nullptr, "SampleRows output table exists");
    Check(sampled_rows_table->num_rows() == 2,
          "SampleRows should limit output row count");
    Check(ReadNumericValue(sampled_rows_table, "x", 0) == 1.0,
          "SampleRows should preserve deterministic input order");

    const std::string bad_sample_rows_json =
        R"({"nodes":[)"
        R"({"id":878,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":879,"type":"SampleRows","name":"BadSample","parameters":{)"
        R"("count":"two"}})"
        R"(],"links":[{"start_node":878,"end_node":879}]})";

    cyxwiz::PipelineExecutor bad_sample_rows_executor;
    Check(!bad_sample_rows_executor.ExecutePipeline(bad_sample_rows_json),
          "SampleRows should reject non-integer count");
    Check(bad_sample_rows_executor.GetLastError().find(
              "SampleRows: count must be an integer >= 0") != std::string::npos,
          "SampleRows count validation error should be specific: " +
              bad_sample_rows_executor.GetLastError());

    const std::string value_counts_json =
        R"({"nodes":[)"
        R"({"id":880,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(duplicates_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":881,"type":"ValueCounts","name":"Counts","parameters":{)"
        R"("column":"x"}})"
        R"(],"links":[{"start_node":880,"end_node":881}]})";

    cyxwiz::PipelineExecutor value_counts_executor;
    Check(value_counts_executor.ExecutePipeline(value_counts_json),
          "ValueCounts should compute grouped counts: " +
              value_counts_executor.GetLastError());
    auto value_counts = registry.GetArrowDataset("ds_valuecounts_881");
    Check(value_counts != nullptr, "ValueCounts output dataset is registered");
    auto value_counts_table = value_counts->GetArrowTable();
    Check(value_counts_table != nullptr, "ValueCounts output table exists");
    Check(value_counts_table->num_rows() == 2,
          "ValueCounts should emit one row per distinct value");
    Check(ReadNumericValue(value_counts_table, "value", 0) == 1.0,
          "ValueCounts should order by count then value");
    Check(ReadNumericValue(value_counts_table, "count", 0) == 2.0,
          "ValueCounts should count duplicate values");

    const std::string bad_value_counts_json =
        R"({"nodes":[)"
        R"({"id":882,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":883,"type":"ValueCounts","name":"BadCounts","parameters":{)"
        R"("column":"missing"}})"
        R"(],"links":[{"start_node":882,"end_node":883}]})";

    cyxwiz::PipelineExecutor bad_value_counts_executor;
    Check(!bad_value_counts_executor.ExecutePipeline(bad_value_counts_json),
          "ValueCounts should reject missing columns");
    Check(bad_value_counts_executor.GetLastError().find(
              "ValueCounts: column 'missing' not found") != std::string::npos,
          "ValueCounts missing-column error should be specific: " +
              bad_value_counts_executor.GetLastError());

    const std::string describe_stats_json =
        R"({"nodes":[)"
        R"({"id":884,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":885,"type":"DescribeStats","name":"Describe","parameters":{}})"
        R"(],"links":[{"start_node":884,"end_node":885}]})";

    cyxwiz::PipelineExecutor describe_stats_executor;
    Check(describe_stats_executor.ExecutePipeline(describe_stats_json),
          "DescribeStats should compute numeric summaries: " +
              describe_stats_executor.GetLastError());
    auto describe_stats =
        registry.GetArrowDataset("ds_describestats_885");
    Check(describe_stats != nullptr,
          "DescribeStats output dataset is registered");
    auto describe_stats_table = describe_stats->GetArrowTable();
    Check(describe_stats_table != nullptr, "DescribeStats output table exists");
    Check(describe_stats_table->num_rows() == 2,
          "DescribeStats should emit one row per numeric column");
    Check(ReadStringValue(describe_stats_table, "column", 0) == "x",
          "DescribeStats should preserve source column names");
    Check(ReadNumericValue(describe_stats_table, "count", 0) == 3.0,
          "DescribeStats should count non-null numeric rows");
    Check(ReadNumericValue(describe_stats_table, "mean", 0) == 2.0,
          "DescribeStats should compute mean");
    Check(ReadNumericValue(describe_stats_table, "min", 0) == 1.0,
          "DescribeStats should compute min");
    Check(ReadNumericValue(describe_stats_table, "max", 0) == 3.0,
          "DescribeStats should compute max");

    const std::string correlation_matrix_json =
        R"({"nodes":[)"
        R"({"id":886,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":887,"type":"CorrelationMatrix","name":"Correlation","parameters":{)"
        R"("method":"pearson"}})"
        R"(],"links":[{"start_node":886,"end_node":887}]})";

    cyxwiz::PipelineExecutor correlation_matrix_executor;
    Check(correlation_matrix_executor.ExecutePipeline(correlation_matrix_json),
          "CorrelationMatrix should compute Pearson correlations: " +
              correlation_matrix_executor.GetLastError());
    auto correlation_matrix =
        registry.GetArrowDataset("ds_correlationmatrix_887");
    Check(correlation_matrix != nullptr,
          "CorrelationMatrix output dataset is registered");
    auto correlation_matrix_table = correlation_matrix->GetArrowTable();
    Check(correlation_matrix_table != nullptr,
          "CorrelationMatrix output table exists");
    Check(correlation_matrix_table->num_rows() == 4,
          "CorrelationMatrix should emit long-form numeric column pairs");
    Check(ReadStringValue(correlation_matrix_table, "column_x", 1) == "x",
          "CorrelationMatrix should preserve left column names");
    Check(ReadStringValue(correlation_matrix_table, "column_y", 1) == "y",
          "CorrelationMatrix should preserve right column names");
    Check(std::fabs(ReadNumericValue(correlation_matrix_table, "correlation", 1) -
                    1.0) < 0.001,
          "CorrelationMatrix should compute perfect positive correlation");

    const std::string bad_correlation_matrix_json =
        R"({"nodes":[)"
        R"({"id":888,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":889,"type":"CorrelationMatrix","name":"BadCorrelation","parameters":{)"
        R"("method":"spearman"}})"
        R"(],"links":[{"start_node":888,"end_node":889}]})";

    cyxwiz::PipelineExecutor bad_correlation_matrix_executor;
    Check(!bad_correlation_matrix_executor.ExecutePipeline(
              bad_correlation_matrix_json),
          "CorrelationMatrix should reject unsupported methods");
    Check(bad_correlation_matrix_executor.GetLastError().find(
              "CorrelationMatrix: only pearson correlation is supported") !=
              std::string::npos,
          "CorrelationMatrix unsupported-method error should be specific: " +
              bad_correlation_matrix_executor.GetLastError());

    const std::string fill_missing_mean_json =
        R"({"nodes":[)"
        R"({"id":63,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(missing_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":64,"type":"FillMissing","name":"Fill","parameters":{)"
        R"("strategy":"MEAN"}})"
        R"(],"links":[{"start_node":63,"end_node":64}]})";

    cyxwiz::PipelineExecutor fill_missing_mean_executor;
    Check(fill_missing_mean_executor.ExecutePipeline(fill_missing_mean_json),
          "FillMissing mean should use column statistics: " +
              fill_missing_mean_executor.GetLastError());
    auto filled = registry.GetArrowDataset("ds_fillmissing_64");
    Check(filled != nullptr, "FillMissing output dataset is registered");
    auto filled_table = filled->GetArrowTable();
    Check(filled_table != nullptr, "FillMissing output table exists");
    Check(std::fabs(ReadNumericValue(filled_table, "x", 1) - 2.0) < 0.001,
          "FillMissing mean should fill x with column mean");
    Check(std::fabs(ReadNumericValue(filled_table, "y", 2) - 15.0) < 0.001,
          "FillMissing mean should fill y with column mean");

    const std::string fill_missing_mean_string_json =
        R"({"nodes":[)"
        R"({"id":371,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(missing_string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":372,"type":"FillMissing","name":"BadMeanFill","parameters":{)"
        R"("strategy":"mean"}})"
        R"(],"links":[{"start_node":371,"end_node":372}]})";

    cyxwiz::PipelineExecutor fill_missing_mean_string_executor;
    Check(!fill_missing_mean_string_executor.ExecutePipeline(
              fill_missing_mean_string_json),
          "FillMissing mean on string columns should fail before partial no-op");
    Check(fill_missing_mean_string_executor.GetLastError().find(
              "FillMissing: strategy 'mean' requires numeric column 'phrase'") !=
              std::string::npos,
          "FillMissing mean string column error should be specific: " +
              fill_missing_mean_string_executor.GetLastError());

    const std::string fill_missing_string_constant_json =
        R"({"nodes":[)"
        R"({"id":184,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(missing_string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":185,"type":"FillMissing","name":"FillString","parameters":{)"
        R"("strategy":"constant","value":"owner's choice"}})"
        R"(],"links":[{"start_node":184,"end_node":185}]})";

    cyxwiz::PipelineExecutor fill_missing_string_constant_executor;
    Check(fill_missing_string_constant_executor.ExecutePipeline(
              fill_missing_string_constant_json),
          "FillMissing constant should quote string fill values: " +
              fill_missing_string_constant_executor.GetLastError());
    auto string_filled = registry.GetArrowDataset("ds_fillmissing_185");
    Check(string_filled != nullptr,
          "FillMissing string constant output dataset is registered");
    auto string_filled_table = string_filled->GetArrowTable();
    Check(string_filled_table != nullptr,
          "FillMissing string constant output table exists");
    Check(ReadStringValue(string_filled_table, "phrase", 0) == "tea cup",
          "FillMissing string constant should preserve existing string values");

    const std::string fill_missing_bad_numeric_constant_json =
        R"({"nodes":[)"
        R"({"id":186,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(missing_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":187,"type":"FillMissing","name":"BadFill","parameters":{)"
        R"("strategy":"constant","value":"not-a-number"}})"
        R"(],"links":[{"start_node":186,"end_node":187}]})";

    cyxwiz::PipelineExecutor fill_missing_bad_numeric_constant_executor;
    Check(!fill_missing_bad_numeric_constant_executor.ExecutePipeline(
              fill_missing_bad_numeric_constant_json),
          "FillMissing bad numeric constant should fail before SQL execution");
    Check(fill_missing_bad_numeric_constant_executor.GetLastError().find(
              "FillMissing: constant value 'not-a-number' is not numeric for column 'x'") !=
              std::string::npos,
          "FillMissing bad numeric constant error should be specific: " +
              fill_missing_bad_numeric_constant_executor.GetLastError());

    const std::string fit_missing_state_json =
        R"({"nodes":[)"
        R"({"id":9101,"type":"DataInput","name":"Training Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(preprocessing_train_csv_path.string()) +
        R"(","type":"csv","has_header":"true","dataset_role":"train"}},)"
        R"({"id":9102,"type":"FillMissing","name":"Fit Missing State","parameters":{)"
        R"("strategy":"mean","columns":"x,y","label_col":"label",)"
        R"("operation_mode":"fit_transform"}})"
        R"(],"links":[{"start_node":9101,"end_node":9102}]})";

    // A node that fits saves its values where the run says (TOFIX253); the
    // file goes to fill_state_path for the Transform Only run below.
    cyxwiz::PipelineExecutor fit_missing_state_executor;
    fit_missing_state_executor.SetArtifactRoot((automatic_state_root / "fit").string());
    Check(fit_missing_state_executor.ExecutePipeline(fit_missing_state_json),
          "FillMissing should fit and save training means: " +
              fit_missing_state_executor.GetLastError());
    const std::string fill_saved = fit_missing_state_executor.GetNodeRunFacts()[9102].fitted_state;
    Check(fs::exists(fill_saved),
          "FillMissing fitted state artifact should be persisted");
    fs::copy_file(fill_saved, fill_state_path, fs::copy_options::overwrite_existing);

    const std::string transform_missing_state_json =
        R"({"nodes":[)"
        R"({"id":9103,"type":"DataInput","name":"Test Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(preprocessing_test_csv_path.string()) +
        R"(","type":"csv","has_header":"true","dataset_role":"test"}},)"
        R"({"id":9104,"type":"FillMissing","name":"Reuse Missing State","parameters":{)"
        R"("strategy":"mean","columns":"x,y","label_col":"label",)"
        R"("operation_mode":"transform_only",)"
        R"("state_path":")" + JsonEscapePath(fill_state_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9103,"end_node":9104}]})";

    cyxwiz::PipelineExecutor transform_missing_state_executor;
    Check(transform_missing_state_executor.ExecutePipeline(
              transform_missing_state_json),
          "FillMissing should reuse training means on test data: " +
              transform_missing_state_executor.GetLastError());
    auto transformed_missing =
        registry.GetArrowDataset("ds_fillmissing_9104");
    Check(transformed_missing != nullptr,
          "FillMissing Transform Only output should be registered");
    Check(std::fabs(ReadNumericValue(
                        transformed_missing->GetArrowTable(), "x", 0) -
                    3.0) < 0.001,
          "FillMissing Transform Only must use training mean 3, not test mean 999");

    const std::string fit_scaler_state_json =
        R"({"nodes":[)"
        R"({"id":9105,"type":"DataInput","name":"Scaler Training Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(scaler_train_csv_path.string()) +
        R"(","type":"csv","has_header":"true","dataset_role":"train"}},)"
        R"({"id":9106,"type":"StandardScaler","name":"Fit Scaler State","parameters":{)"
        R"("columns":"x","label_col":"label","with_mean":"true",)"
        R"("with_std":"true","operation_mode":"fit_transform"}})"
        R"(],"links":[{"start_node":9105,"end_node":9106}]})";

    cyxwiz::PipelineExecutor fit_scaler_state_executor;
    fit_scaler_state_executor.SetArtifactRoot((automatic_state_root / "fit").string());
    Check(fit_scaler_state_executor.ExecutePipeline(fit_scaler_state_json),
          "StandardScaler should fit and save training statistics: " +
              fit_scaler_state_executor.GetLastError());
    const std::string scaler_saved = fit_scaler_state_executor.GetNodeRunFacts()[9106].fitted_state;
    Check(fs::exists(scaler_saved),
          "StandardScaler fitted state artifact should be persisted");
    fs::copy_file(scaler_saved, scaler_state_path, fs::copy_options::overwrite_existing);

    const std::string automatic_preprocessing_state_json =
        R"({"nodes":[)"
        R"({"id":9120,"type":"DataInput","name":"Automatic State Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(preprocessing_train_csv_path.string()) +
        R"(","file_type":"csv","has_header":"true","dataset_role":"train"}},)"
        R"({"id":9121,"type":"FillMissing","name":"Automatic Missing State","parameters":{)"
        R"("strategy":"mean","columns":"x,y","label_col":"label",)"
        R"("operation_mode":"fit_transform"}},)"
        R"({"id":9122,"type":"StandardScaler","name":"Automatic Scaler State","parameters":{)"
        R"("columns":"x,y","label_col":"label","with_mean":"true",)"
        R"("with_std":"true","operation_mode":"fit_transform"}})"
        R"(],"links":[{"start_node":9120,"end_node":9121},)"
        R"({"start_node":9121,"end_node":9122}]})";

    cyxwiz::PipelineExecutor automatic_preprocessing_state_executor;
    automatic_preprocessing_state_executor.SetArtifactRoot(
        automatic_state_root.string());
    Check(automatic_preprocessing_state_executor.ExecutePipeline(
              automatic_preprocessing_state_json),
          "fitted preprocessors should receive engine-managed state paths: " +
              automatic_preprocessing_state_executor.GetLastError());
    size_t automatic_state_files = 0;
    if (fs::exists(automatic_state_root / "preprocessing")) {
        for (const auto& entry : fs::recursive_directory_iterator(
                 automatic_state_root / "preprocessing")) {
            const std::string filename =
                entry.path().filename().string();
            constexpr const char* suffix = ".cyxstate.json";
            constexpr size_t suffix_size = 14;
            if (entry.is_regular_file() &&
                filename.size() >= suffix_size &&
                filename.compare(filename.size() - suffix_size,
                                 suffix_size, suffix) == 0) {
                ++automatic_state_files;
            }
        }
    }
    Check(automatic_state_files == 2,
          "one run should persist one automatic artifact for Missing Value "
          "and one for Standard Scaler");

    const std::string transform_scaler_state_json =
        R"({"nodes":[)"
        R"({"id":9107,"type":"DataInput","name":"Scaler Test Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(scaler_test_csv_path.string()) +
        R"(","type":"csv","has_header":"true","dataset_role":"test"}},)"
        R"({"id":9108,"type":"StandardScaler","name":"Reuse Scaler State","parameters":{)"
        R"("columns":"x","label_col":"label","with_mean":"true",)"
        R"("with_std":"true","operation_mode":"transform_only",)"
        R"("state_path":")" +
        JsonEscapePath(scaler_state_path.string()) +
        R"("}})"
        R"(],"links":[{"start_node":9107,"end_node":9108}]})";

    cyxwiz::PipelineExecutor transform_scaler_state_executor;
    Check(transform_scaler_state_executor.ExecutePipeline(
              transform_scaler_state_json),
          "StandardScaler should reuse training statistics on test data: " +
              transform_scaler_state_executor.GetLastError());
    auto transformed_scaler =
        registry.GetArrowDataset("ds_operator_StandardScaler_9108");
    Check(transformed_scaler != nullptr,
          "StandardScaler Transform Only output should be registered");
    Check(std::fabs(ReadNumericValue(
                        transformed_scaler->GetArrowTable(), "x", 0)) <
              0.001,
          "StandardScaler Transform Only must map training mean 3 to zero");

    const std::string leakage_guard_json =
        R"({"nodes":[)"
        R"({"id":9109,"type":"DataInput","name":"Evaluation Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(scaler_test_csv_path.string()) +
        R"(","type":"csv","has_header":"true","dataset_role":"test"}},)"
        R"({"id":9110,"type":"StandardScaler","name":"Bad Evaluation Fit","parameters":{)"
        R"("columns":"x","operation_mode":"fit_transform"}})"
        R"(],"links":[{"start_node":9109,"end_node":9110}]})";

    cyxwiz::PipelineExecutor leakage_guard_executor;
    Check(!leakage_guard_executor.ExecutePipeline(leakage_guard_json),
          "Fit + Transform should be rejected for test-role data");
    Check(leakage_guard_executor.GetLastError().find(
              "cannot Fit + Transform data whose Dataset role is 'test'") !=
              std::string::npos,
          "leakage guard should explain Transform Only correction: " +
              leakage_guard_executor.GetLastError());

    const std::string missing_state_path_json =
        R"({"nodes":[)"
        R"({"id":9111,"type":"DataInput","name":"Evaluation Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(scaler_test_csv_path.string()) +
        R"(","type":"csv","has_header":"true","dataset_role":"test"}},)"
        R"({"id":9112,"type":"StandardScaler","name":"Missing State Path","parameters":{)"
        R"("columns":"x","operation_mode":"transform_only"}})"
        R"(],"links":[{"start_node":9111,"end_node":9112}]})";

    cyxwiz::PipelineExecutor missing_state_path_executor;
    Check(!missing_state_path_executor.ExecutePipeline(
              missing_state_path_json),
          "Transform Only should fail before execution without a state path");
    Check(missing_state_path_executor.GetLastError().find(
              "is not ready: Transform Only needs fitted values") !=
              std::string::npos,
          "missing state path should include a corrective diagnostic: " +
              missing_state_path_executor.GetLastError());

    const std::string string_replace_json =
        R"({"nodes":[)"
        R"({"id":65,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":66,"type":"StringManipulation","name":"Replace","parameters":{)"
        R"("column":"phrase","operation":"REPLACE","param1":"tea","param2":"coffee"}})"
        R"(],"links":[{"start_node":65,"end_node":66}]})";

    cyxwiz::PipelineExecutor string_replace_executor;
    Check(string_replace_executor.ExecutePipeline(string_replace_json),
          "StringManipulation replace should execute real replacement: " +
              string_replace_executor.GetLastError());
    auto replaced = registry.GetArrowDataset("ds_string_66");
    Check(replaced != nullptr, "StringManipulation replace output dataset is registered");
    auto replaced_table = replaced->GetArrowTable();
    Check(replaced_table != nullptr, "StringManipulation replace output table exists");
    Check(ReadStringValue(replaced_table, "phrase_modified", 0) == "coffee cup",
          "StringManipulation replace should change matching text");

    const std::string string_substring_json =
        R"({"nodes":[)"
        R"({"id":67,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":68,"type":"StringManipulation","name":"Substring","parameters":{)"
        R"("column":"phrase","operation":"substring","param1":"1","param2":"3"}})"
        R"(],"links":[{"start_node":67,"end_node":68}]})";

    cyxwiz::PipelineExecutor string_substring_executor;
    Check(string_substring_executor.ExecutePipeline(string_substring_json),
          "StringManipulation substring should execute real substring: " +
              string_substring_executor.GetLastError());
    auto substring = registry.GetArrowDataset("ds_string_68");
    Check(substring != nullptr, "StringManipulation substring output dataset is registered");
    auto substring_table = substring->GetArrowTable();
    Check(substring_table != nullptr, "StringManipulation substring output table exists");
    Check(ReadStringValue(substring_table, "phrase_modified", 0) == "tea",
          "StringManipulation substring should use param1 start and param2 length");

    const std::string bad_string_operation_json =
        R"({"nodes":[)"
        R"({"id":69,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":70,"type":"StringManipulation","name":"BadStringOp","parameters":{)"
        R"("column":"phrase","operation":"reverse"}})"
        R"(],"links":[{"start_node":69,"end_node":70}]})";

    cyxwiz::PipelineExecutor bad_string_operation_executor;
    Check(!bad_string_operation_executor.ExecutePipeline(bad_string_operation_json),
          "StringManipulation unknown operation should fail validation");
    Check(bad_string_operation_executor.GetLastError().find(
              "StringManipulation operation 'reverse' is not supported") !=
              std::string::npos,
          "StringManipulation unknown operation error should be specific: " +
              bad_string_operation_executor.GetLastError());

    const std::string uppercase_replace_missing_param_json =
        R"({"nodes":[)"
        R"({"id":331,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":332,"type":"StringManipulation","name":"BadReplace","parameters":{)"
        R"("column":"phrase","operation":"REPLACE"}})"
        R"(],"links":[{"start_node":331,"end_node":332}]})";

    cyxwiz::PipelineExecutor uppercase_replace_missing_param_executor;
    Check(!uppercase_replace_missing_param_executor.ExecutePipeline(
              uppercase_replace_missing_param_json),
          "StringManipulation uppercase replace without param1 should fail validation");
    Check(uppercase_replace_missing_param_executor.GetLastError().find(
              "StringManipulation replace requires param1") != std::string::npos,
          "StringManipulation uppercase replace missing param1 error should be "
          "specific: " +
              uppercase_replace_missing_param_executor.GetLastError());

    const std::string numeric_string_manipulation_json =
        R"({"nodes":[)"
        R"({"id":87,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":88,"type":"StringManipulation","name":"BadStringColumn","parameters":{)"
        R"("column":"x","operation":"lower"}})"
        R"(],"links":[{"start_node":87,"end_node":88}]})";

    cyxwiz::PipelineExecutor numeric_string_manipulation_executor;
    Check(!numeric_string_manipulation_executor.ExecutePipeline(
              numeric_string_manipulation_json),
          "StringManipulation on numeric column should fail schema validation");
    Check(numeric_string_manipulation_executor.GetLastError().find(
              "StringManipulation: column 'x' must be string") !=
              std::string::npos,
          "StringManipulation numeric column error should be specific: " +
              numeric_string_manipulation_executor.GetLastError());

    const std::string text_clean_node_json =
        R"({"nodes":[)"
        R"({"id":152,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":153,"type":"TextCleanNode","name":"Clean","parameters":{)"
        R"("text_column":"phrase","lowercase":"TRUE"}})"
        R"(],"links":[{"start_node":152,"end_node":153}]})";

    cyxwiz::PipelineExecutor text_clean_node_executor;
    Check(text_clean_node_executor.ExecutePipeline(text_clean_node_json),
          "TextCleanNode should validate and quote text column: " +
              text_clean_node_executor.GetLastError());
    auto text_clean = registry.GetArrowDataset("ds_textclean_153");
    Check(text_clean != nullptr, "TextCleanNode output dataset is registered");
    auto text_clean_table = text_clean->GetArrowTable();
    Check(text_clean_table != nullptr, "TextCleanNode output table exists");
    Check(ReadStringValue(text_clean_table, "phrase_cleaned", 0) == "tea cup",
          "TextCleanNode should write cleaned output column");

    const std::string text_clean_alias_json =
        R"({"nodes":[)"
        R"({"id":252,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":253,"type":"TextClean","name":"CleanAlias","parameters":{)"
        R"("text_column":"phrase","lowercase":"TRUE"}})"
        R"(],"links":[{"start_node":252,"end_node":253}]})";

    cyxwiz::PipelineExecutor text_clean_alias_executor;
    Check(text_clean_alias_executor.ExecutePipeline(text_clean_alias_json),
          "TextClean legacy alias should validate and quote text column: " +
              text_clean_alias_executor.GetLastError());
    auto text_clean_alias = registry.GetArrowDataset("ds_textclean_253");
    Check(text_clean_alias != nullptr,
          "TextClean legacy alias output dataset is registered");
    auto text_clean_alias_table = text_clean_alias->GetArrowTable();
    Check(text_clean_alias_table != nullptr,
          "TextClean legacy alias output table exists");
    Check(ReadStringValue(text_clean_alias_table, "phrase_cleaned", 0) == "tea cup",
          "TextClean legacy alias should write cleaned output column");

    // Special characters go; letters of every script stay (TOFIX129 D8).
    const fs::path script_csv_path = fs::temp_directory_path() / "cyxwiz_pipeline_executor_scripts.csv";
    {
        std::ofstream script_csv(script_csv_path, std::ios::binary);
        script_csv << "phrase\n\"Caf\xC3\xA9 \xC3\x9C" "ber, \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82! 42%\"\n";
    }
    const std::string text_clean_scripts_json =
        R"({"nodes":[)"
        R"({"id":254,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(script_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":255,"type":"TextCleanNode","name":"CleanScripts","parameters":{)"
        R"("text_column":"phrase","lowercase":"true","remove_special_chars":"true"}})"
        R"(],"links":[{"start_node":254,"end_node":255}]})";
    cyxwiz::PipelineExecutor text_clean_scripts_executor;
    Check(text_clean_scripts_executor.ExecutePipeline(text_clean_scripts_json),
          "TextCleanNode on accented and Cyrillic text: " + text_clean_scripts_executor.GetLastError());
    auto text_clean_scripts = registry.GetArrowDataset("ds_textclean_255");
    Check(text_clean_scripts != nullptr && text_clean_scripts->GetArrowTable() != nullptr,
          "TextCleanNode scripts output is registered");
    Check(ReadStringValue(text_clean_scripts->GetArrowTable(), "phrase_cleaned", 0) ==
              "caf\xC3\xA9 \xC3\xBC" "ber \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 42",
          "TextCleanNode keeps letters of every script: " +
              ReadStringValue(text_clean_scripts->GetArrowTable(), "phrase_cleaned", 0));
    fs::remove(script_csv_path);

    const std::string text_clean_stopwords_json =
        R"({"nodes":[)"
        R"({"id":166,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":167,"type":"TextClean","name":"UnsupportedStopwords","parameters":{)"
        R"("text_column":"phrase","remove_stopwords":"TRUE"}})"
        R"(],"links":[{"start_node":166,"end_node":167}]})";

    cyxwiz::PipelineExecutor text_clean_stopwords_executor;
    Check(!text_clean_stopwords_executor.ExecutePipeline(
              text_clean_stopwords_json),
          "TextClean remove_stopwords should fail closed");
    Check(text_clean_stopwords_executor.GetLastError().find(
              "TextClean remove_stopwords is not supported") !=
              std::string::npos,
          "TextClean remove_stopwords error should be specific: " +
              text_clean_stopwords_executor.GetLastError());

    const std::string text_clean_bad_boolean_json =
        R"({"nodes":[)"
        R"({"id":329,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":330,"type":"TextClean","name":"BadCleanFlag","parameters":{)"
        R"("text_column":"phrase","lowercase":"maybe"}})"
        R"(],"links":[{"start_node":329,"end_node":330}]})";

    cyxwiz::PipelineExecutor text_clean_bad_boolean_executor;
    Check(!text_clean_bad_boolean_executor.ExecutePipeline(
              text_clean_bad_boolean_json),
          "TextClean malformed lowercase should fail validation");
    Check(text_clean_bad_boolean_executor.GetLastError().find(
              "TextClean: 'lowercase' must be 'true' or 'false'") !=
              std::string::npos,
          "TextClean lowercase validation should be specific: " +
              text_clean_bad_boolean_executor.GetLastError());

    const std::string text_tokenize_json =
        R"({"nodes":[)"
        R"({"id":154,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":155,"type":"TextTokenize","name":"Tokenize","parameters":{)"
        R"("text_col":"phrase","method":"WORD"}})"
        R"(],"links":[{"start_node":154,"end_node":155}]})";

    cyxwiz::PipelineExecutor text_tokenize_executor;
    Check(text_tokenize_executor.ExecutePipeline(text_tokenize_json),
          "TextTokenize should validate and quote text column: " +
              text_tokenize_executor.GetLastError());
    auto text_tokenized = registry.GetArrowDataset("ds_operator_TextTokenize_155");
    Check(text_tokenized != nullptr, "TextTokenize output dataset is registered");
    auto text_tokenized_table = text_tokenized->GetArrowTable();
    Check(text_tokenized_table != nullptr, "TextTokenize output table exists");
    Check(text_tokenized_table->schema()->GetFieldIndex("tok_0") >= 0,
          "TextTokenize should write token feature columns");

    const std::string text_vectorize_json =
        R"({"nodes":[)"
        R"({"id":156,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":157,"type":"TextVectorize","name":"Vectorize","parameters":{)"
        R"("text_col":"phrase","method":"COUNT"}})"
        R"(],"links":[{"start_node":156,"end_node":157}]})";

    cyxwiz::PipelineExecutor text_vectorize_executor;
    Check(text_vectorize_executor.ExecutePipeline(text_vectorize_json),
          "TextVectorize should validate and quote text column: " +
              text_vectorize_executor.GetLastError());
    auto text_vectorized = registry.GetArrowDataset("ds_operator_TextVectorize_157");
    Check(text_vectorized != nullptr, "TextVectorize output dataset is registered");
    auto text_vectorized_table = text_vectorized->GetArrowTable();
    Check(text_vectorized_table != nullptr, "TextVectorize output table exists");
    Check(text_vectorized_table->schema()->GetFieldIndex("count_0") >= 0,
          "TextVectorize should write count feature columns");

    const std::string text_clean_numeric_column_json =
        R"({"nodes":[)"
        R"({"id":158,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":159,"type":"TextClean","name":"BadClean","parameters":{)"
        R"("text_column":"x","lowercase":"true"}})"
        R"(],"links":[{"start_node":158,"end_node":159}]})";

    cyxwiz::PipelineExecutor text_clean_numeric_column_executor;
    Check(!text_clean_numeric_column_executor.ExecutePipeline(
              text_clean_numeric_column_json),
          "TextClean on numeric column should fail schema validation");
    Check(text_clean_numeric_column_executor.GetLastError().find(
              "TextClean: column 'x' must be string") != std::string::npos,
          "TextClean numeric column error should be specific: " +
              text_clean_numeric_column_executor.GetLastError());

    const std::string text_vectorize_missing_column_json =
        R"({"nodes":[)"
        R"({"id":160,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":161,"type":"TextVectorize","name":"MissingVectorize","parameters":{)"
        R"("text_col":"missing","method":"count"}})"
        R"(],"links":[{"start_node":160,"end_node":161}]})";

    cyxwiz::PipelineExecutor text_vectorize_missing_column_executor;
    Check(!text_vectorize_missing_column_executor.ExecutePipeline(
              text_vectorize_missing_column_json),
          "TextVectorize missing text column should fail schema validation");
    Check(text_vectorize_missing_column_executor.GetLastError().find(
              "TextVectorize: text column 'missing' not found") != std::string::npos,
          "TextVectorize missing column error should be specific: " +
              text_vectorize_missing_column_executor.GetLastError());

    const std::string bad_text_tokenize_method_json =
        R"({"nodes":[)"
        R"({"id":162,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":163,"type":"TextTokenize","name":"BadTokenizeMethod","parameters":{)"
        R"("text_col":"phrase","tokenizer_type":"9"}})"
        R"(],"links":[{"start_node":162,"end_node":163}]})";

    cyxwiz::PipelineExecutor bad_text_tokenize_method_executor;
    Check(!bad_text_tokenize_method_executor.ExecutePipeline(
              bad_text_tokenize_method_json),
          "TextTokenize unsupported tokenizer_type should fail validation");
    Check(bad_text_tokenize_method_executor.GetLastError().find(
              "TextTokenize tokenizer_type '9' is not supported") !=
              std::string::npos,
          "TextTokenize unsupported tokenizer_type error should be specific: " +
              bad_text_tokenize_method_executor.GetLastError());

    // The legacy spelling selects the numeric operator when tokenizer_type is
    // present. Both routes must accept BPE; the string-only transform is separate.
    for (const std::string runtime_name : {"TextTokenize", "TextTokenizer"}) {
        std::string bpe_json = bad_text_tokenize_method_json;
        const std::string old_setting = R"("tokenizer_type":"9")";
        bpe_json.replace(bpe_json.find(old_setting), old_setting.size(),
            R"("tokenizer_type":"3","lowercase":"false","min_word_freq":"1","max_vocab_size":"512","max_length":"32")");
        const std::string old_type = R"("type":"TextTokenize")";
        bpe_json.replace(bpe_json.find(old_type), old_type.size(),
                         "\"type\":\"" + runtime_name + "\"");
        cyxwiz::PipelineExecutor bpe_executor;
        Check(bpe_executor.ExecutePipeline(bpe_json),
              "BPE numeric pipeline route should execute: " + bpe_executor.GetLastError());
        auto bpe_dataset = registry.GetArrowDataset("ds_operator_" + runtime_name + "_163");
        Check(bpe_dataset != nullptr, "BPE pipeline registers token output");
        auto bpe_table = bpe_dataset->GetArrowTable();
        Check(bpe_table && bpe_table->num_rows() == 2 && bpe_table->num_columns() == 32,
              "BPE pipeline preserves row count and requested token width");
    }

    const std::string bad_text_vectorize_method_json =
        R"({"nodes":[)"
        R"({"id":164,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":165,"type":"TextVectorize","name":"BadVectorizeMethod","parameters":{)"
        R"("text_col":"phrase","norm":"cosine"}})"
        R"(],"links":[{"start_node":164,"end_node":165}]})";

    cyxwiz::PipelineExecutor bad_text_vectorize_method_executor;
    Check(!bad_text_vectorize_method_executor.ExecutePipeline(
              bad_text_vectorize_method_json),
          "TextVectorize unsupported norm should fail validation");
    Check(bad_text_vectorize_method_executor.GetLastError().find(
              "TextVectorize norm 'cosine' is not supported") !=
              std::string::npos,
          "TextVectorize unsupported norm error should be specific: " +
              bad_text_vectorize_method_executor.GetLastError());

    const std::string text_vectorize_ngram_json =
        R"({"nodes":[)"
        R"({"id":213,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":214,"type":"TextVectorize","name":"TextVectorizeNGram","parameters":{)"
        R"("text_col":"phrase","ngram_range":"1,2"}})"
        R"(],"links":[{"start_node":213,"end_node":214}]})";

    cyxwiz::PipelineExecutor text_vectorize_ngram_executor;
    Check(text_vectorize_ngram_executor.ExecutePipeline(
              text_vectorize_ngram_json),
          "TextVectorize ngram_range=1,2 should be supported: " +
              text_vectorize_ngram_executor.GetLastError());
    check_operator_field("ds_operator_TextVectorize_214", "count_0",
                         "TextVectorize ngram_range=1,2");

    const std::string count_vectorizer_binary_json =
        R"({"nodes":[)"
        R"({"id":215,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":216,"type":"CountVectorizer","name":"CountVectorizerBinary","parameters":{)"
        R"("text_col":"phrase","binary":"true"}})"
        R"(],"links":[{"start_node":215,"end_node":216}]})";

    cyxwiz::PipelineExecutor count_vectorizer_binary_executor;
    Check(count_vectorizer_binary_executor.ExecutePipeline(
              count_vectorizer_binary_json),
          "CountVectorizer binary=true should execute: " +
              count_vectorizer_binary_executor.GetLastError());
    check_operator_field("ds_operator_CountVectorizer_216", "count_0",
                         "CountVectorizer binary=true");

    const std::string count_vectorizer_bad_binary_json =
        R"({"nodes":[)"
        R"({"id":219,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":220,"type":"CountVectorizer","name":"MalformedBinary","parameters":{)"
        R"("text_col":"phrase","binary":"maybe"}})"
        R"(],"links":[{"start_node":219,"end_node":220}]})";

    cyxwiz::PipelineExecutor count_vectorizer_bad_binary_executor;
    Check(!count_vectorizer_bad_binary_executor.ExecutePipeline(
              count_vectorizer_bad_binary_json),
          "CountVectorizer malformed binary should fail validation");
    Check(count_vectorizer_bad_binary_executor.GetLastError().find(
              "CountVectorizer binary 'maybe' is not supported") !=
              std::string::npos,
          "CountVectorizer malformed binary error should be specific: " +
              count_vectorizer_bad_binary_executor.GetLastError());

    const std::string count_vectorizer_sparse_json =
        R"({"nodes":[)"
        R"({"id":221,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":224,"type":"CountVectorizer","name":"SparseCountVectorizer","parameters":{)"
        R"("text_col":"phrase","output_format":"sparse"}})"
        R"(],"links":[{"start_node":221,"end_node":224}]})";

    // Sparse output runs in the pipeline run (TOFIX178 S0-f): the node's
    // result is a CSR feature dataset.
    cyxwiz::PipelineExecutor count_vectorizer_sparse_executor;
    Check(count_vectorizer_sparse_executor.ExecutePipeline(
              count_vectorizer_sparse_json),
          "CountVectorizer sparse output runs in the pipeline run: " +
              count_vectorizer_sparse_executor.GetLastError());
    Check(cyxwiz::DataRegistry::Instance().IsSparseFeatureDataset("ds_operator_CountVectorizer_224"),
          "CountVectorizer sparse output is registered as sparse features");
    count_vectorizer_sparse_executor.ReleaseAll();
    Check(!cyxwiz::DataRegistry::Instance().GetArrowDataset(
              "ds_operator_CountVectorizer_224"),
          "rejected sparse output must not publish an Arrow dataset");

    const std::string tfidf_vectorizer_min_df_json =
        R"({"nodes":[)"
        R"({"id":217,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":218,"type":"TFIDFVectorizer","name":"TfidfVectorizerMinDf","parameters":{)"
        R"("text_col":"phrase","min_df":"2"}})"
        R"(],"links":[{"start_node":217,"end_node":218}]})";

    cyxwiz::PipelineExecutor tfidf_vectorizer_min_df_executor;
    Check(tfidf_vectorizer_min_df_executor.ExecutePipeline(
              tfidf_vectorizer_min_df_json),
          "TFIDFVectorizer min_df=2 should be supported");

    const std::string tfidf_vectorizer_bad_bool_json =
        R"({"nodes":[)"
        R"({"id":221,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":222,"type":"TFIDFVectorizer","name":"BadTfidfBool","parameters":{)"
        R"("text_col":"phrase","use_idf":"maybe"}})"
        R"(],"links":[{"start_node":221,"end_node":222}]})";

    cyxwiz::PipelineExecutor tfidf_vectorizer_bad_bool_executor;
    Check(!tfidf_vectorizer_bad_bool_executor.ExecutePipeline(
              tfidf_vectorizer_bad_bool_json),
          "TFIDFVectorizer malformed boolean should fail validation");
    Check(tfidf_vectorizer_bad_bool_executor.GetLastError().find(
              "TFIDFVectorizer: 'use_idf' must be 'true' or 'false'") !=
              std::string::npos,
          "TFIDFVectorizer malformed boolean error should be specific: " +
              tfidf_vectorizer_bad_bool_executor.GetLastError());

    const std::string binning_node_json =
        R"({"nodes":[)"
        R"({"id":71,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":72,"type":"BinningNode","name":"Bin","parameters":{)"
        R"("columns":"x","method":"equal_width","n_bins":"2"}})"
        R"(],"links":[{"start_node":71,"end_node":72}]})";

    cyxwiz::PipelineExecutor binning_node_executor;
    Check(binning_node_executor.ExecutePipeline(binning_node_json),
          "BinningNode equal_width should execute real bins: " +
              binning_node_executor.GetLastError());
    auto binned = registry.GetArrowDataset("ds_binning_72");
    Check(binned != nullptr, "BinningNode output dataset is registered");
    auto binned_table = binned->GetArrowTable();
    Check(binned_table != nullptr, "BinningNode output table exists");
    Check(binned_table->num_columns() == 3,
          "BinningNode output should only add the requested bin column");
    Check(ReadNumericValue(binned_table, "x_bin", 0) == 1.0,
          "BinningNode equal_width should place minimum in first bin");
    Check(ReadNumericValue(binned_table, "x_bin", 2) == 2.0,
          "BinningNode equal_width should place maximum in last bin");

    const std::string binning_equal_frequency_alias_json =
        R"({"nodes":[)"
        R"({"id":197,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":198,"type":"Binning","name":"BinAlias","parameters":{)"
        R"("columns":"x","method":"equal_frequency","n_bins":"2"}})"
        R"(],"links":[{"start_node":197,"end_node":198}]})";

    cyxwiz::PipelineExecutor binning_equal_frequency_alias_executor;
    Check(binning_equal_frequency_alias_executor.ExecutePipeline(
              binning_equal_frequency_alias_json),
          "Binning equal_frequency alias should execute equal-frequency bins: " +
              binning_equal_frequency_alias_executor.GetLastError());
    auto alias_binned = registry.GetArrowDataset("ds_binning_198");
    Check(alias_binned != nullptr,
          "Binning equal_frequency alias output dataset is registered");
    auto alias_binned_table = alias_binned->GetArrowTable();
    Check(alias_binned_table != nullptr,
          "Binning equal_frequency alias output table exists");
    Check(alias_binned_table->num_columns() == 3,
          "Binning equal_frequency alias should add one bin column");
    Check(ReadNumericValue(alias_binned_table, "x_bin", 0) == 1.0,
          "Binning equal_frequency alias should route to equal_freq bins");

    const std::string missing_binning_column_json =
        R"({"nodes":[)"
        R"({"id":73,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":74,"type":"Binning","name":"MissingBinColumn","parameters":{)"
        R"("method":"equal_width","n_bins":"2"}})"
        R"(],"links":[{"start_node":73,"end_node":74}]})";

    cyxwiz::PipelineExecutor missing_binning_column_executor;
    Check(!missing_binning_column_executor.ExecutePipeline(missing_binning_column_json),
          "Binning missing columns should fail validation");
    Check(missing_binning_column_executor.GetLastError().find(
              "missing required parameter 'columns'") != std::string::npos,
          "Binning missing columns validation should be specific: " +
              missing_binning_column_executor.GetLastError());

    const std::string bad_binning_method_json =
        R"({"nodes":[)"
        R"({"id":75,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":76,"type":"Binning","name":"BadBinMethod","parameters":{)"
        R"("columns":"x","method":"quantile","n_bins":"2"}})"
        R"(],"links":[{"start_node":75,"end_node":76}]})";

    cyxwiz::PipelineExecutor bad_binning_method_executor;
    Check(!bad_binning_method_executor.ExecutePipeline(bad_binning_method_json),
          "Binning unknown method should fail validation");
    Check(bad_binning_method_executor.GetLastError().find(
              "Binning method 'quantile' is not supported") != std::string::npos,
          "Binning unknown method validation should be specific: " +
              bad_binning_method_executor.GetLastError());

    const std::string text_binning_json =
        R"({"nodes":[)"
        R"({"id":89,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":90,"type":"Binning","name":"TextBin","parameters":{)"
        R"("columns":"phrase","method":"equal_width","n_bins":"2"}})"
        R"(],"links":[{"start_node":89,"end_node":90}]})";

    cyxwiz::PipelineExecutor text_binning_executor;
    Check(!text_binning_executor.ExecutePipeline(text_binning_json),
          "Binning on text column should fail schema validation");
    Check(text_binning_executor.GetLastError().find(
              "Binning: column 'phrase' must be numeric") != std::string::npos,
          "Binning text column error should be specific: " +
              text_binning_executor.GetLastError());

    const std::string polynomial_node_json =
        R"({"nodes":[)"
        R"({"id":77,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":78,"type":"PolynomialFeaturesNode","name":"Poly","parameters":{)"
        R"("columns":"x","degree":"3"}})"
        R"(],"links":[{"start_node":77,"end_node":78}]})";

    cyxwiz::PipelineExecutor polynomial_node_executor;
    Check(polynomial_node_executor.ExecutePipeline(polynomial_node_json),
          "PolynomialFeaturesNode should generate requested powers: " +
              polynomial_node_executor.GetLastError());
    auto polynomial = registry.GetArrowDataset("ds_poly_78");
    Check(polynomial != nullptr, "PolynomialFeaturesNode output dataset is registered");
    auto polynomial_table = polynomial->GetArrowTable();
    Check(polynomial_table != nullptr, "PolynomialFeaturesNode output table exists");
    Check(polynomial_table->num_columns() == 4,
          "PolynomialFeaturesNode degree 3 should add squared and cubed columns");
    Check(ReadNumericValue(polynomial_table, "x_squared", 2) == 9.0,
          "PolynomialFeaturesNode should compute squared values");
    Check(ReadNumericValue(polynomial_table, "x_cubed", 2) == 27.0,
          "PolynomialFeaturesNode should compute cubed values");

    const std::string polynomial_alias_json =
        R"({"nodes":[)"
        R"({"id":277,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":278,"type":"PolynomialFeatures","name":"PolyAlias","parameters":{)"
        R"("columns":"x","degree":"2"}})"
        R"(],"links":[{"start_node":277,"end_node":278}]})";

    cyxwiz::PipelineExecutor polynomial_alias_executor;
    Check(polynomial_alias_executor.ExecutePipeline(polynomial_alias_json),
          "PolynomialFeatures legacy alias should generate requested powers: " +
              polynomial_alias_executor.GetLastError());
    auto polynomial_alias = registry.GetArrowDataset("ds_poly_278");
    Check(polynomial_alias != nullptr,
          "PolynomialFeatures legacy alias output dataset is registered");
    auto polynomial_alias_table = polynomial_alias->GetArrowTable();
    Check(polynomial_alias_table != nullptr,
          "PolynomialFeatures legacy alias output table exists");
    Check(ReadNumericValue(polynomial_alias_table, "x_squared", 2) == 9.0,
          "PolynomialFeatures legacy alias should compute squared values");

    const std::string bad_polynomial_degree_json =
        R"({"nodes":[)"
        R"({"id":79,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":80,"type":"PolynomialFeatures","name":"BadPolyDegree","parameters":{)"
        R"("columns":"x","degree":"1"}})"
        R"(],"links":[{"start_node":79,"end_node":80}]})";

    cyxwiz::PipelineExecutor bad_polynomial_degree_executor;
    Check(!bad_polynomial_degree_executor.ExecutePipeline(bad_polynomial_degree_json),
          "PolynomialFeatures degree 1 should fail validation");
    Check(bad_polynomial_degree_executor.GetLastError().find(
              "PolynomialFeatures degree must be an integer >= 2") !=
              std::string::npos,
          "PolynomialFeatures degree validation should be specific: " +
              bad_polynomial_degree_executor.GetLastError());

    const std::string multi_column_polynomial_json =
        R"({"nodes":[)"
        R"({"id":81,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":82,"type":"PolynomialFeatures","name":"MultiPoly","parameters":{)"
        R"("columns":"x,y","degree":"2"}})"
        R"(],"links":[{"start_node":81,"end_node":82}]})";

    cyxwiz::PipelineExecutor multi_column_polynomial_executor;
    Check(!multi_column_polynomial_executor.ExecutePipeline(multi_column_polynomial_json),
          "PolynomialFeatures comma-separated columns should fail validation");
    Check(multi_column_polynomial_executor.GetLastError().find(
              "PolynomialFeatures columns supports exactly one column") !=
              std::string::npos,
          "PolynomialFeatures multi-column validation should be specific: " +
              multi_column_polynomial_executor.GetLastError());

    const std::string missing_polynomial_column_json =
        R"({"nodes":[)"
        R"({"id":91,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":92,"type":"PolynomialFeatures","name":"MissingPolyColumn","parameters":{)"
        R"("columns":"missing","degree":"2"}})"
        R"(],"links":[{"start_node":91,"end_node":92}]})";

    cyxwiz::PipelineExecutor missing_polynomial_column_executor;
    Check(!missing_polynomial_column_executor.ExecutePipeline(
              missing_polynomial_column_json),
          "PolynomialFeatures missing input column should fail schema validation");
    Check(missing_polynomial_column_executor.GetLastError().find(
              "PolynomialFeatures: column 'missing' not found") !=
              std::string::npos,
          "PolynomialFeatures missing column error should be specific: " +
              missing_polynomial_column_executor.GetLastError());

    const std::string remove_duplicates_columns_json =
        R"({"nodes":[)"
        R"({"id":180,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(duplicates_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":181,"type":"RemoveDuplicates","name":"Dedup","parameters":{)"
        R"("columns":" x "}})"
        R"(],"links":[{"start_node":180,"end_node":181}]})";

    cyxwiz::PipelineExecutor remove_duplicates_columns_executor;
    Check(remove_duplicates_columns_executor.ExecutePipeline(
              remove_duplicates_columns_json),
          "RemoveDuplicates should validate and quote selected dedupe columns: " +
              remove_duplicates_columns_executor.GetLastError());
    auto deduped = registry.GetArrowDataset("ds_dedup_181");
    Check(deduped != nullptr, "RemoveDuplicates column output dataset is registered");
    auto deduped_table = deduped->GetArrowTable();
    Check(deduped_table != nullptr, "RemoveDuplicates column output table exists");
    Check(deduped_table->num_rows() == 2,
          "RemoveDuplicates columns should keep one row per x value");
    Check(deduped_table->schema()->GetFieldIndex("x") >= 0 &&
              deduped_table->schema()->GetFieldIndex("y") >= 0,
          "RemoveDuplicates columns should preserve the original schema");

    const std::string missing_remove_duplicates_column_json =
        R"({"nodes":[)"
        R"({"id":182,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" +
        JsonEscapePath(duplicates_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":183,"type":"RemoveDuplicates","name":"DedupMissing","parameters":{)"
        R"("columns":"missing"}})"
        R"(],"links":[{"start_node":182,"end_node":183}]})";

    cyxwiz::PipelineExecutor missing_remove_duplicates_column_executor;
    Check(!missing_remove_duplicates_column_executor.ExecutePipeline(
              missing_remove_duplicates_column_json),
          "RemoveDuplicates missing input column should fail schema validation");
    Check(missing_remove_duplicates_column_executor.GetLastError().find(
              "RemoveDuplicates: column 'missing' not found") !=
              std::string::npos,
          "RemoveDuplicates missing column error should be specific: " +
              missing_remove_duplicates_column_executor.GetLastError());

    const std::string select_columns_json =
        R"({"nodes":[)"
        R"({"id":93,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":94,"type":"SelectColumns","name":"Select","parameters":{)"
        R"("columns":" y , x "}})"
        R"(],"links":[{"start_node":93,"end_node":94}]})";

    cyxwiz::PipelineExecutor select_columns_executor;
    Check(select_columns_executor.ExecutePipeline(select_columns_json),
          "SelectColumns should validate and quote requested columns: " +
              select_columns_executor.GetLastError());
    auto selected = registry.GetArrowDataset("ds_select_94");
    Check(selected != nullptr, "SelectColumns output dataset is registered");
    auto selected_table = selected->GetArrowTable();
    Check(selected_table != nullptr, "SelectColumns output table exists");
    Check(selected_table->num_columns() == 2,
          "SelectColumns should keep only requested columns");
    Check(selected_table->schema()->field(0)->name() == "y",
          "SelectColumns should preserve requested order");
    Check(selected_table->schema()->field(1)->name() == "x",
          "SelectColumns should trim requested column names");

    const std::string missing_select_column_json =
        R"({"nodes":[)"
        R"({"id":95,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":96,"type":"SelectColumns","name":"SelectMissing","parameters":{)"
        R"("columns":"x,missing"}})"
        R"(],"links":[{"start_node":95,"end_node":96}]})";

    cyxwiz::PipelineExecutor missing_select_column_executor;
    Check(!missing_select_column_executor.ExecutePipeline(
              missing_select_column_json),
          "SelectColumns missing input column should fail schema validation");
    Check(missing_select_column_executor.GetLastError().find(
              "SelectColumns: column 'missing' not found") !=
              std::string::npos,
          "SelectColumns missing column error should be specific: " +
              missing_select_column_executor.GetLastError());

    const std::string sort_rows_json =
        R"({"nodes":[)"
        R"({"id":97,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":98,"type":"SortRows","name":"Sort","parameters":{)"
        R"("columns":" y ","order":"DESC"}})"
        R"(],"links":[{"start_node":97,"end_node":98}]})";

    cyxwiz::PipelineExecutor sort_rows_executor;
    Check(sort_rows_executor.ExecutePipeline(sort_rows_json),
          "SortRows should validate and quote requested columns: " +
              sort_rows_executor.GetLastError());
    auto sorted = registry.GetArrowDataset("ds_sort_98");
    Check(sorted != nullptr, "SortRows output dataset is registered");
    auto sorted_table = sorted->GetArrowTable();
    Check(sorted_table != nullptr, "SortRows output table exists");
    Check(ReadNumericValue(sorted_table, "y", 0) == 30.0,
          "SortRows should apply requested descending order");

    const std::string missing_sort_column_json =
        R"({"nodes":[)"
        R"({"id":99,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":100,"type":"SortRows","name":"SortMissing","parameters":{)"
        R"("columns":"missing","order":"ASC"}})"
        R"(],"links":[{"start_node":99,"end_node":100}]})";

    cyxwiz::PipelineExecutor missing_sort_column_executor;
    Check(!missing_sort_column_executor.ExecutePipeline(
              missing_sort_column_json),
          "SortRows missing input column should fail schema validation");
    Check(missing_sort_column_executor.GetLastError().find(
              "SortRows: column 'missing' not found") != std::string::npos,
          "SortRows missing column error should be specific: " +
              missing_sort_column_executor.GetLastError());

    const std::string sort_ascending_false_json =
        R"({"nodes":[)"
        R"({"id":114,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":115,"type":"SortRows","name":"SortLegacyAscending","parameters":{)"
        R"("columns":" y ","ascending":"false"}})"
        R"(],"links":[{"start_node":114,"end_node":115}]})";

    cyxwiz::PipelineExecutor sort_ascending_false_executor;
    Check(sort_ascending_false_executor.ExecutePipeline(sort_ascending_false_json),
          "SortRows should honor legacy ascending=false: " +
              sort_ascending_false_executor.GetLastError());
    auto sorted_desc = registry.GetArrowDataset("ds_sort_115");
    Check(sorted_desc != nullptr, "SortRows ascending=false output dataset is registered");
    auto sorted_desc_table = sorted_desc->GetArrowTable();
    Check(sorted_desc_table != nullptr, "SortRows ascending=false output table exists");
    Check(ReadNumericValue(sorted_desc_table, "y", 0) == 30.0,
          "SortRows ascending=false should sort descending");

    const std::string bad_sort_order_json =
        R"({"nodes":[)"
        R"({"id":116,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":117,"type":"SortRows","name":"SortBadOrder","parameters":{)"
        R"("columns":"y","order":"SIDEWAYS"}})"
        R"(],"links":[{"start_node":116,"end_node":117}]})";

    cyxwiz::PipelineExecutor bad_sort_order_executor;
    Check(!bad_sort_order_executor.ExecutePipeline(bad_sort_order_json),
          "SortRows unsupported order should fail validation");
    Check(bad_sort_order_executor.GetLastError().find(
              "SortRows order 'SIDEWAYS' is not supported") != std::string::npos,
          "SortRows unsupported order error should be specific: " +
              bad_sort_order_executor.GetLastError());

    const std::string group_by_json =
        R"({"nodes":[)"
        R"({"id":107,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":108,"type":"GroupBy","name":"Group","parameters":{)"
        R"("group_columns":" x ","aggregations":"COUNT(*) AS count_rows"}})"
        R"(],"links":[{"start_node":107,"end_node":108}]})";

    cyxwiz::PipelineExecutor group_by_executor;
    Check(group_by_executor.ExecutePipeline(group_by_json),
          "GroupBy should validate and quote group columns: " +
              group_by_executor.GetLastError());
    auto grouped = registry.GetArrowDataset("ds_groupby_108");
    Check(grouped != nullptr, "GroupBy output dataset is registered");
    auto grouped_table = grouped->GetArrowTable();
    Check(grouped_table != nullptr, "GroupBy output table exists");
    Check(grouped_table->num_rows() == 3,
          "GroupBy x should produce one group per x fixture value");
    Check(grouped_table->schema()->GetFieldIndex("count_rows") >= 0,
          "GroupBy should preserve aggregation alias");

    const std::string legacy_group_by_json =
        R"({"nodes":[)"
        R"({"id":126,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":127,"type":"GroupBy","name":"LegacyGroup","parameters":{)"
        R"("group_by":"x","aggregations":"COUNT(*) AS count_rows"}})"
        R"(],"links":[{"start_node":126,"end_node":127}]})";

    cyxwiz::PipelineExecutor legacy_group_by_executor;
    Check(legacy_group_by_executor.ExecutePipeline(legacy_group_by_json),
          "GroupBy should migrate the saved UI group_by alias: " +
              legacy_group_by_executor.GetLastError());
    auto legacy_grouped = registry.GetArrowDataset("ds_groupby_127");
    Check(legacy_grouped != nullptr &&
              legacy_grouped->GetArrowTable() != nullptr &&
              legacy_grouped->GetArrowTable()->num_rows() == 3,
          "GroupBy legacy group_by alias should preserve grouping behavior");

    const std::string group_by_multi_agg_json =
        R"({"nodes":[)"
        R"({"id":118,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":119,"type":"GroupBy","name":"GroupMulti","parameters":{)"
        R"("group_columns":"x","aggregations":"COUNT(*) AS count_rows, SUM(y), SUM(y) AS total_y"}})"
        R"(],"links":[{"start_node":118,"end_node":119}]})";

    cyxwiz::PipelineExecutor group_by_multi_agg_executor;
    Check(group_by_multi_agg_executor.ExecutePipeline(group_by_multi_agg_json),
          "GroupBy should accept schema-checked aggregate functions: " +
              group_by_multi_agg_executor.GetLastError());
    auto grouped_multi = registry.GetArrowDataset("ds_groupby_119");
    Check(grouped_multi != nullptr, "GroupBy multi-agg output dataset is registered");
    auto grouped_multi_table = grouped_multi->GetArrowTable();
    Check(grouped_multi_table != nullptr, "GroupBy multi-agg output table exists");
    Check(grouped_multi_table->schema()->GetFieldIndex("total_y") >= 0,
          "GroupBy should preserve SUM aggregation alias");
    // Whole numbers sum to a whole number, not to text, under the same name
    // with or without an alias.
    for (const char* name : {"total_y", "sum(y)"}) {
        const auto sum = grouped_multi_table->schema()->GetFieldByName(name);
        Check(sum && sum->type()->id() == arrow::Type::INT64,
              std::string("GroupBy SUM of whole numbers should be a whole number: ") + name + " is " +
                  (sum ? sum->type()->ToString() : "missing"));
    }

    const std::string missing_group_column_json =
        R"({"nodes":[)"
        R"({"id":109,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":110,"type":"GroupBy","name":"GroupMissing","parameters":{)"
        R"("group_columns":"missing","aggregations":"COUNT(*) AS count_rows"}})"
        R"(],"links":[{"start_node":109,"end_node":110}]})";

    cyxwiz::PipelineExecutor missing_group_column_executor;
    Check(!missing_group_column_executor.ExecutePipeline(
              missing_group_column_json),
          "GroupBy missing group column should fail schema validation");
    Check(missing_group_column_executor.GetLastError().find(
              "GroupBy: column 'missing' not found") != std::string::npos,
          "GroupBy missing column error should be specific: " +
              missing_group_column_executor.GetLastError());

    const std::string missing_group_aggregation_column_json =
        R"({"nodes":[)"
        R"({"id":120,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":121,"type":"GroupBy","name":"GroupMissingAgg","parameters":{)"
        R"("group_columns":"x","aggregations":"SUM(missing) AS total_missing"}})"
        R"(],"links":[{"start_node":120,"end_node":121}]})";

    cyxwiz::PipelineExecutor missing_group_aggregation_column_executor;
    Check(!missing_group_aggregation_column_executor.ExecutePipeline(
              missing_group_aggregation_column_json),
          "GroupBy missing aggregation column should fail schema validation");
    Check(missing_group_aggregation_column_executor.GetLastError().find(
              "GroupBy: aggregation column 'missing' not found") !=
              std::string::npos,
          "GroupBy missing aggregation column error should be specific: " +
              missing_group_aggregation_column_executor.GetLastError());

    const std::string text_sum_group_json =
        R"({"nodes":[)"
        R"({"id":122,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":123,"type":"GroupBy","name":"GroupTextSum","parameters":{)"
        R"("group_columns":"phrase","aggregations":"SUM(phrase) AS total_phrase"}})"
        R"(],"links":[{"start_node":122,"end_node":123}]})";

    cyxwiz::PipelineExecutor text_sum_group_executor;
    Check(!text_sum_group_executor.ExecutePipeline(text_sum_group_json),
          "GroupBy numeric aggregation on text should fail type validation");
    Check(text_sum_group_executor.GetLastError().find(
              "GroupBy: aggregation column 'phrase' must be numeric for SUM") !=
              std::string::npos,
          "GroupBy text SUM error should be specific: " +
              text_sum_group_executor.GetLastError());

    const std::string raw_group_aggregation_json =
        R"({"nodes":[)"
        R"({"id":124,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":125,"type":"GroupBy","name":"GroupRawAgg","parameters":{)"
        R"("group_columns":"x","aggregations":"COUNT(*) FILTER (WHERE y > 10) AS filtered_count"}})"
        R"(],"links":[{"start_node":124,"end_node":125}]})";

    cyxwiz::PipelineExecutor raw_group_aggregation_executor;
    Check(!raw_group_aggregation_executor.ExecutePipeline(
              raw_group_aggregation_json),
          "GroupBy raw SQL aggregation fragments should fail validation");
    Check(raw_group_aggregation_executor.GetLastError().find(
              "GroupBy: unsupported aggregation") != std::string::npos,
          "GroupBy raw SQL aggregation error should be specific: " +
              raw_group_aggregation_executor.GetLastError());

    const std::string ts_window_json =
        R"({"nodes":[)"
        R"({"id":140,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":141,"type":"TSWindow","name":"Window","parameters":{)"
        R"("value_col":"x","input_width":"2","shift":"1"}})"
        R"(],"links":[{"start_node":140,"end_node":141}]})";

    cyxwiz::PipelineExecutor ts_window_executor;
    Check(ts_window_executor.ExecutePipeline(ts_window_json),
          "TSWindow should validate and quote numeric target column: " +
              ts_window_executor.GetLastError());
    auto ts_window = registry.GetArrowDataset("ds_operator_TSWindow_141");
    Check(ts_window != nullptr, "TSWindow output dataset is registered");
    auto ts_window_table = ts_window->GetArrowTable();
    Check(ts_window_table != nullptr, "TSWindow output table exists");
    Check(ts_window_table->schema()->GetFieldIndex("x_0") >= 0,
          "TSWindow should write window feature columns");

    const std::string ts_features_json =
        R"({"nodes":[)"
        R"({"id":142,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":143,"type":"TSFeatures","name":"Features","parameters":{)"
        R"("value_col":"y","rolling_windows":"2"}})"
        R"(],"links":[{"start_node":142,"end_node":143}]})";

    cyxwiz::PipelineExecutor ts_features_executor;
    Check(ts_features_executor.ExecutePipeline(ts_features_json),
          "TSFeatures should validate and quote numeric source column: " +
              ts_features_executor.GetLastError());
    auto ts_features = registry.GetArrowDataset("ds_operator_TSFeatures_143");
    Check(ts_features != nullptr, "TSFeatures output dataset is registered");
    auto ts_features_table = ts_features->GetArrowTable();
    Check(ts_features_table != nullptr, "TSFeatures output table exists");
    Check(std::fabs(ReadNumericValue(ts_features_table, "y_roll_2_mean", 0) - 15.0) <
              0.001,
          "TSFeatures rolling mean should use requested column");

    const std::string time_series_lag_json =
        R"({"nodes":[)"
        R"({"id":144,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":145,"type":"TimeSeriesLag","name":"Lag","parameters":{)"
        R"("columns":"y","lag_periods":"1"}})"
        R"(],"links":[{"start_node":144,"end_node":145}]})";

    cyxwiz::PipelineExecutor time_series_lag_executor;
    Check(time_series_lag_executor.ExecutePipeline(time_series_lag_json),
          "TimeSeriesLag should validate and quote numeric source column: " +
              time_series_lag_executor.GetLastError());
    auto ts_lag = registry.GetArrowDataset("ds_tslag_145");
    Check(ts_lag != nullptr, "TimeSeriesLag output dataset is registered");
    auto ts_lag_table = ts_lag->GetArrowTable();
    Check(ts_lag_table != nullptr, "TimeSeriesLag output table exists");
    Check(ReadNumericValue(ts_lag_table, "y_lag1", 1) == 10.0,
          "TimeSeriesLag should create requested lag column");

    const std::string ts_lag_alias_json =
        R"({"nodes":[)"
        R"({"id":244,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":245,"type":"TSLag","name":"LagAlias","parameters":{)"
        R"("columns":"y","lag_periods":"1"}})"
        R"(],"links":[{"start_node":244,"end_node":245}]})";

    cyxwiz::PipelineExecutor ts_lag_alias_executor;
    Check(ts_lag_alias_executor.ExecutePipeline(ts_lag_alias_json),
          "TSLag legacy alias should validate and quote numeric source column: " +
              ts_lag_alias_executor.GetLastError());
    auto ts_lag_alias = registry.GetArrowDataset("ds_tslag_245");
    Check(ts_lag_alias != nullptr,
          "TSLag legacy alias output dataset is registered");
    auto ts_lag_alias_table = ts_lag_alias->GetArrowTable();
    Check(ts_lag_alias_table != nullptr,
          "TSLag legacy alias output table exists");
    Check(ReadNumericValue(ts_lag_alias_table, "y_lag1", 1) == 10.0,
          "TSLag legacy alias should create requested lag column");

    const std::string ts_diff_json =
        R"({"nodes":[)"
        R"({"id":146,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":147,"type":"TSDiff","name":"Diff","parameters":{)"
        R"("value_col":"y","columns":"y","order":"1"}})"
        R"(],"links":[{"start_node":146,"end_node":147}]})";

    cyxwiz::PipelineExecutor ts_diff_executor;
    Check(ts_diff_executor.ExecutePipeline(ts_diff_json),
          "TSDiff should validate and quote numeric source column: " +
              ts_diff_executor.GetLastError());
    auto ts_diff = registry.GetArrowDataset("ds_operator_TSDiff_147");
    Check(ts_diff != nullptr, "TSDiff output dataset is registered");
    auto ts_diff_table = ts_diff->GetArrowTable();
    Check(ts_diff_table != nullptr, "TSDiff output table exists");
    Check(ReadNumericValue(ts_diff_table, "y", 0) == 10.0,
          "TSDiff should replace requested column with differenced values");

    const std::string ts_features_text_column_json =
        R"({"nodes":[)"
        R"({"id":148,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(string_csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":149,"type":"TSFeatures","name":"BadFeatures","parameters":{)"
        R"("value_col":"phrase","rolling_windows":"2"}})"
        R"(],"links":[{"start_node":148,"end_node":149}]})";

    cyxwiz::PipelineExecutor ts_features_text_column_executor;
    Check(!ts_features_text_column_executor.ExecutePipeline(
              ts_features_text_column_json),
          "TSFeatures on text column should fail schema validation");
    Check(ts_features_text_column_executor.GetLastError().find(
              "TSFeatures: value column 'phrase' must be numeric") !=
              std::string::npos,
          "TSFeatures text column error should be specific: " +
              ts_features_text_column_executor.GetLastError());

    const std::string ts_diff_missing_column_json =
        R"({"nodes":[)"
        R"({"id":150,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":151,"type":"TSDiff","name":"MissingDiff","parameters":{)"
        R"("value_col":"missing","columns":"missing","order":"1"}})"
        R"(],"links":[{"start_node":150,"end_node":151}]})";

    cyxwiz::PipelineExecutor ts_diff_missing_column_executor;
    Check(!ts_diff_missing_column_executor.ExecutePipeline(
              ts_diff_missing_column_json),
          "TSDiff missing input column should fail schema validation");
    Check(ts_diff_missing_column_executor.GetLastError().find(
              "TSDiff: value column 'missing' not found") != std::string::npos,
          "TSDiff missing column error should be specific: " +
              ts_diff_missing_column_executor.GetLastError());

    const std::string table_splitter_json =
        R"({"nodes":[)"
        R"({"id":83,"type":"DataInput","name":"Input","parameters":{)"
        R"("source_type":"file","file_path":")" + JsonEscapePath(csv_path.string()) +
        R"(","type":"csv","has_header":"true"}},)"
        R"({"id":84,"type":"TableSplitter","name":"Split","parameters":{)"
        R"("split_row":"1"}})"
        R"(],"links":[{"start_node":83,"end_node":84}]})";

    cyxwiz::PipelineExecutor table_splitter_executor;
    Check(!table_splitter_executor.ExecutePipeline(table_splitter_json),
          "TableSplitter should fail closed until multi-output routing exists");
    Check(table_splitter_executor.GetLastError().find(
              "pin-aware multi-output routing") != std::string::npos,
          "TableSplitter fail-closed error should explain routing limitation: " +
              table_splitter_executor.GetLastError());

    registry.UnloadDataset("ds_datainput_1");
    registry.UnloadDataset("ds_operator_StandardScaler_2");
    registry.UnloadDataset("ds_operator_ACFNode_202");
    registry.UnloadDataset("ds_operator_DecisionTreeClassifier_211");
    registry.UnloadDataset("ds_operator_RandomForestClassifier_213");
    registry.UnloadDataset("ds_operator_GradientBoostingClassifier_219");
    registry.UnloadDataset("ds_input_133");
    registry.UnloadDataset("ds_select_134");
    registry.UnloadDataset("ds_datainput_300");
    registry.UnloadDataset("ds_datainput_302");
    registry.UnloadDataset("ds_datainput_304");
    registry.UnloadDataset("ds_datainput_306");
    registry.UnloadDataset("ds_datainput_308");
    registry.UnloadDataset("ds_datainput_310");
    registry.UnloadDataset("ds_datainput_188");
    registry.UnloadDataset("ds_filter_189");
    registry.UnloadDataset("ds_datainput_190");
    registry.UnloadDataset("ds_filter_191");
    registry.UnloadDataset("ds_datainput_192");
    registry.UnloadDataset("ds_datainput_194");
    registry.UnloadDataset("ds_datainput_3");
    registry.UnloadDataset("ds_datainput_35");
    registry.UnloadDataset("ds_datainput_139");
    registry.UnloadDataset("ds_datainput_135");
    registry.UnloadDataset("saved_alias");
    registry.UnloadDataset("ds_datainput_37");
    registry.UnloadDataset("ds_datainput_43");
    registry.UnloadDataset("ds_renamed_44");
    registry.UnloadDataset("ds_datainput_47");
    registry.UnloadDataset("ds_datainput_101");
    registry.UnloadDataset("ds_datainput_102");
    registry.UnloadDataset("ds_join_103");
    registry.UnloadDataset("ds_datainput_104");
    registry.UnloadDataset("ds_datainput_105");
    registry.UnloadDataset("ds_datainput_49");
    registry.UnloadDataset("ds_newheaders_50");
    registry.UnloadDataset("ds_datainput_53");
    registry.UnloadDataset("ds_cropped_54");
    registry.UnloadDataset("ds_datainput_55");
    registry.UnloadDataset("ds_datainput_59");
    registry.UnloadDataset("ds_math_60");
    registry.UnloadDataset("ds_datainput_85");
    registry.UnloadDataset("ds_math_86");
    registry.UnloadDataset("ds_datainput_61");
    registry.UnloadDataset("ds_datainput_63");
    registry.UnloadDataset("ds_fillmissing_64");
    registry.UnloadDataset("ds_datainput_184");
    registry.UnloadDataset("ds_fillmissing_185");
    registry.UnloadDataset("ds_datainput_186");
    registry.UnloadDataset("ds_datainput_9101");
    registry.UnloadDataset("ds_fillmissing_9102");
    registry.UnloadDataset("ds_datainput_9103");
    registry.UnloadDataset("ds_fillmissing_9104");
    registry.UnloadDataset("ds_datainput_9105");
    registry.UnloadDataset("ds_operator_StandardScaler_9106");
    registry.UnloadDataset("ds_datainput_9107");
    registry.UnloadDataset("ds_operator_StandardScaler_9108");
    registry.UnloadDataset("ds_datainput_9120");
    registry.UnloadDataset("ds_fillmissing_9121");
    registry.UnloadDataset("ds_operator_StandardScaler_9122");
    registry.UnloadDataset("ds_datainput_65");
    registry.UnloadDataset("ds_string_66");
    registry.UnloadDataset("ds_datainput_67");
    registry.UnloadDataset("ds_string_68");
    registry.UnloadDataset("ds_datainput_87");
    registry.UnloadDataset("ds_datainput_152");
    registry.UnloadDataset("ds_textclean_153");
    registry.UnloadDataset("ds_datainput_154");
    registry.UnloadDataset("ds_operator_TextTokenize_155");
    registry.UnloadDataset("ds_datainput_156");
    registry.UnloadDataset("ds_operator_TextVectorize_157");
    registry.UnloadDataset("ds_datainput_158");
    registry.UnloadDataset("ds_datainput_160");
    registry.UnloadDataset("ds_datainput_222");
    registry.UnloadDataset("ds_operator_TreeModelPredictor_223");
    registry.UnloadDataset("ds_datainput_9201");
    registry.UnloadDataset("ds_operator_LinearRegressionNode_9202");
    registry.UnloadDataset("ds_operator_RegressionModelPredictor_9203");
    registry.UnloadDataset("ds_datainput_71");
    registry.UnloadDataset("ds_binning_72");
    registry.UnloadDataset("ds_datainput_197");
    registry.UnloadDataset("ds_binning_198");
    registry.UnloadDataset("ds_datainput_89");
    registry.UnloadDataset("ds_datainput_77");
    registry.UnloadDataset("ds_poly_78");
    registry.UnloadDataset("ds_datainput_91");
    registry.UnloadDataset("ds_datainput_93");
    registry.UnloadDataset("ds_select_94");
    registry.UnloadDataset("ds_datainput_95");
    registry.UnloadDataset("ds_datainput_97");
    registry.UnloadDataset("ds_sort_98");
    registry.UnloadDataset("ds_datainput_99");
    registry.UnloadDataset("ds_datainput_114");
    registry.UnloadDataset("ds_sort_115");
    registry.UnloadDataset("ds_datainput_107");
    registry.UnloadDataset("ds_groupby_108");
    registry.UnloadDataset("ds_datainput_118");
    registry.UnloadDataset("ds_groupby_119");
    registry.UnloadDataset("ds_datainput_109");
    registry.UnloadDataset("ds_datainput_120");
    registry.UnloadDataset("ds_datainput_122");
    registry.UnloadDataset("ds_datainput_124");
    registry.UnloadDataset("ds_datainput_140");
    registry.UnloadDataset("ds_operator_TSWindow_141");
    registry.UnloadDataset("ds_datainput_142");
    registry.UnloadDataset("ds_operator_TSFeatures_143");
    registry.UnloadDataset("ds_datainput_144");
    registry.UnloadDataset("ds_tslag_145");
    registry.UnloadDataset("ds_datainput_146");
    registry.UnloadDataset("ds_operator_TSDiff_147");
    registry.UnloadDataset("ds_datainput_148");
    registry.UnloadDataset("ds_datainput_150");
    registry.UnloadDataset("ds_datainput_83");
    registry.UnloadDataset("ds_operator_StandardScaler_5004");
    registry.UnloadDataset("ds_operator_StandardScaler_6002");
    fs::remove(csv_path);
    fs::remove(decision_tree_csv_path);
    fs::remove(decision_tree_model_path);
    fs::remove(random_forest_model_path);
    fs::remove(gradient_boosting_model_path);
    fs::remove(ts_analysis_csv_path);
    fs::remove(export_csv_path);
    fs::remove(export_csv_alias_path);
    fs::remove_all(default_export_root);
    fs::remove_all(export_parquet_dir);
    fs::remove(data_output_path_alias_csv_path);
    fs::remove(save_dataset_csv_path);
    fs::remove(save_dataset_file_type_parquet_path);
    fs::remove(missing_csv_path);
    fs::remove(missing_token_csv_path);
    fs::remove(string_csv_path);
    fs::remove(missing_string_csv_path);
    fs::remove(preprocessing_train_csv_path);
    fs::remove(preprocessing_test_csv_path);
    fs::remove(scaler_train_csv_path);
    fs::remove(scaler_test_csv_path);
    fs::remove(fill_state_path);
    fs::remove(scaler_state_path);
    fs::remove_all(automatic_state_root);
    fs::remove_all(regression_artifact_root);
    fs::remove(sequence_vocab_csv_path);

    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    return 0;
}
