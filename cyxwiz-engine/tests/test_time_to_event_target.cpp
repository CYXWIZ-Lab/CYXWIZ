// Time to event (TOFIX269 269.1): the target a graph with a Cox Loss compiles
// to, its compile checks, the batchers' [B, 2] (time, event) targets, the
// end-of-pass row checks and the strata read by row; engine vs engine. The
// Cox Loss's maths and the C-index are checked against PyTorch and lifelines
// in test_computation_truth_time_to_event. Also the committed classic Cox
// model example (TOFIX269 269.2) run as a pipeline.

#include "../src/core/arrow_dataset.h"
#include "../src/core/arrow_number.h"
#include "../src/core/concordance_collector.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/debug_loss_metric_explainer.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/checkpoint_manifest.h"
#include "../src/core/graph_document.h"
#include "../src/core/parquet_arrow_batcher.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/pipeline_runtime_capabilities.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/prefetch_batcher.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/test_dataset_selection.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_manager.h"
#include "../src/core/training_trace_collector.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/role_transform.h"
#include "../src/core/time_to_event_target.h"
#include "computation_truth/test_device_selection.h"
#include "oracle/training_oracle_test.h"

#include <arrow/api.h>
#include <arrow/array/concatenate.h>
#include <arrow/csv/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>
#include <cyxwiz/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <limits>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int data = -1;
    int split = -1;
    int loss = -1;
    int next_node = 1, next_pin = 1, next_link = 1;

    int Add(gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (auto& [key, value] : params) node.parameters[key] = value;
        nodes.push_back(node);
        return node.id;
    }
    gui::MLNode& Node(int id) {
        for (auto& node : nodes)
            if (node.id == id) return node;
        throw std::runtime_error("no node");
    }
    void Connect(int from, int to, size_t out = 0, size_t in = 0) {
        gui::NodeLink link;
        link.id = next_link++;
        link.from_node = from;
        link.from_pin = Node(from).outputs.at(out).id;
        link.to_node = to;
        link.to_pin = Node(to).inputs.at(in).id;
        links.push_back(link);
    }
};

// Data Input (label `time`, event `event`) -> Data Split -> Data Loader ->
// Dense 8 -> ReLU -> Dense `outputs` -> loss -> Adam; `second`: a second loss.
Graph MakeGraph(const std::string& dataset, const std::string& event, gui::NodeType loss, size_t outputs,
                bool second = false, const std::string& label = "time") {
    Graph g;
    std::map<std::string, std::string> params{
        {"dataset_name", dataset}, {"label_column", label}, {"file_category", "tabular"}};
    if (!event.empty()) params["event_column"] = event;
    g.data = g.Add(gui::NodeType::DataInput, "Rows", params);
    g.split = g.Add(gui::NodeType::DataSplit, "Split");
    const int loader = g.Add(gui::NodeType::DataLoader, "Loader", {{"batch_size", "16"}});
    g.Connect(g.data, g.split);
    g.Connect(g.split, loader);
    const int hidden = g.Add(gui::NodeType::Dense, "Hidden", {{"units", "8"}});
    const int relu = g.Add(gui::NodeType::ReLU, "ReLU");
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", std::to_string(outputs)}});
    g.Connect(loader, hidden);
    g.Connect(hidden, relu);
    g.Connect(relu, head);
    g.loss = g.Add(loss, "Risk");
    const int adam = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(head, g.loss, 0, 0);
    g.Connect(loader, g.loss, 1, 1);
    g.Connect(g.loss, adam, 0, 0);
    if (second) {
        const int other = g.Add(gui::NodeType::MSELoss, "Other");
        g.Connect(head, other, 0, 0);
        g.Connect(loader, other, 1, 1);
        g.Connect(other, adam, 0, 0);
    }
    return g;
}

// 40 rows: x0, x1, time, event, group.
std::shared_ptr<arrow::Table> Table(const std::vector<double>& times, const std::vector<double>& events) {
    arrow::FloatBuilder x0, x1;
    arrow::DoubleBuilder time, event;
    arrow::StringBuilder group;
    for (size_t i = 0; i < times.size(); ++i) {
        (void)x0.Append(static_cast<float>(i) * 0.1f);
        (void)x1.Append(static_cast<float>(i % 3));
        (void)time.Append(times[i]);
        (void)event.Append(events[i]);
        (void)group.Append(i % 2 == 0 ? "A" : "B");
    }
    std::shared_ptr<arrow::Array> a, b, t, e, s;
    (void)x0.Finish(&a);
    (void)x1.Finish(&b);
    (void)time.Finish(&t);
    (void)event.Finish(&e);
    (void)group.Finish(&s);
    return arrow::Table::Make(
        arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                       arrow::field("time", arrow::float64()), arrow::field("event", arrow::float64()),
                       arrow::field("group", arrow::utf8())}),
        {a, b, t, e, s});
}

std::vector<double> Times() {
    std::vector<double> out;
    for (int i = 0; i < 40; ++i) out.push_back(1.0 + i * 2.5);
    return out;
}
std::vector<double> Events() {
    std::vector<double> out;
    for (int i = 0; i < 40; ++i) out.push_back(i % 3 == 0 ? 0.0 : 1.0);
    return out;
}

std::string IssuesText(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        text += "\n    " +
                std::string(issue.level == cyxwiz::IssueLevel::Error     ? "Error"
                            : issue.level == cyxwiz::IssueLevel::Warning ? "Warning"
                                                                         : "Info") +
                " [" + issue.node_name + "] " + issue.message;
    return text;
}

const cyxwiz::ValidationIssue* Find(const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level,
                                    const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == level && issue.message.find(words) != std::string::npos) return &issue;
    return nullptr;
}

// The Parquet file of `table` in row groups of 7 rows, in the temp folder.
std::filesystem::path WriteParquet(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    const auto path = std::filesystem::temp_directory_path() / (name + ".parquet");
    auto out = arrow::io::FileOutputStream::Open(path.string());
    Check(out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 7).ok() &&
              (*out)->Close().ok(),
          "the Parquet file " + name + " is written");
    return path;
}

// The times of the rows the batcher's part visits, in the order visited
// (Times() are all different: a time names its row).
std::vector<double> VisitedTimes(const cyxwiz::IBatcher& batcher, std::string& error) {
    std::vector<double> times;
    const bool read = batcher.VisitPartColumns(
        {"time"},
        [&times](const std::vector<std::shared_ptr<arrow::ChunkedArray>>& columns, const std::vector<int64_t>& rows,
                 std::string&) {
            std::vector<double> piece;
            cyxwiz::ColumnNumbersAt(*columns[0], 0, rows, piece);
            times.insert(times.end(), piece.begin(), piece.end());
            return true;
        },
        error);
    if (!read) times.clear();
    return times;
}

// The rows a batcher serves over one epoch, sorted.
std::vector<int64_t> ServedRows(cyxwiz::IBatcher& batcher) {
    std::vector<int64_t> rows;
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        if (batch.size == 0) break;
        rows.insert(rows.end(), batch.row_ids.begin(), batch.row_ids.end());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// Row numbers of visited times (time = 1 + 2.5 row).
std::vector<int64_t> RowsOfTimes(const std::vector<double>& times) {
    std::vector<int64_t> rows;
    for (const double t : times) rows.push_back(static_cast<int64_t>(std::llround((t - 1.0) / 2.5)));
    std::sort(rows.begin(), rows.end());
    return rows;
}

cyxwiz::TrainingConfiguration Compile(const std::string& name, const std::shared_ptr<arrow::Table>& table,
                                      const std::string& event, gui::NodeType loss, size_t outputs = 1,
                                      bool second = false, Graph* out = nullptr) {
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, name);
    Graph g = MakeGraph(name, event, loss, outputs, second);
    auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    if (out) *out = g;
    return config;
}

void CheckLocalRisk() {
    using namespace cyxwiz;
    using T = gui::NodeType;
    Check(CheckDebugPredictionTargetShapes({1, 1}, {1, 2}, T::CoxLoss).compatible &&
          CheckDebugPredictionTargetShapes({8}, {8, 2}, T::CoxLoss).compatible,
          "one log risk and two target fields have matching batch axes");
    Check(!CheckDebugPredictionTargetShapes({2, 2}, {2, 2}, T::CoxLoss).compatible &&
          !CheckDebugPredictionTargetShapes({2, 1}, {1, 2}, T::CoxLoss).compatible,
          "reject two scores and unequal batch axes");
    DataRegistry::Instance().RegisterArrowTable(Table(Times(), Events()), "tte_debug");
    auto compile = [](int batch, T loss) {
        auto g = MakeGraph("tte_debug", loss == T::CoxLoss ? "event" : "", loss, 1);
        auto& split = g.Node(g.split).parameters;
        split["train_ratio"] = "0.7";
        split["val_ratio"] = "0.3";
        split["test_ratio"] = "0";
        split["shuffle"] = "false";
        split["stratified"] = "false";
        for (auto& node : g.nodes)
            if (node.type == T::DataLoader) node.parameters["batch_size"] = std::to_string(batch);
        return GraphCompiler{}.Compile(g.nodes, g.links, true);
    };
    auto config = compile(28, T::CoxLoss);
    Check(config.is_valid && !Find(config, IssueLevel::Warning, "more than half"),
          "full risk set is normal" + IssuesText(config));
    Check(Find(compile(29, T::CoxLoss), IssueLevel::Error, "larger than") &&
          Find(compile(28, T::MSELoss), IssueLevel::Warning, "more than half"),
          "retain oversized error and ordinary batch warning");
    DebugSampleRequest request;
    request.index = 27;
    auto ordinary = compile(8, T::MSELoss);
    auto one = MakeDebugSample(ordinary, request);
    Check(one.ok() && one.item_indices == std::vector<size_t>{27},
          "an ordinary regression keeps its single selected sample");
    request.count = 8;  // Layer capture cannot turn the split boundary into a mixed comparison.
    for (size_t selected : {27u, 39u}) {
        request.index = selected;
        auto sample = MakeDebugSample(config, request);
        const size_t expected = selected == 27 ? 28 : 12;
        Check(sample.ok() && sample.item_indices.size() == expected && sample.item_indices.front() == selected &&
              std::set<size_t>(sample.item_indices.begin(), sample.item_indices.end()).size() == expected &&
              std::all_of(sample.item_indices.begin(), sample.item_indices.end(), [=](size_t i) {
                  return (i < 28) == (selected < 28);
              }), "selected row first, unique peers in the same part: " + sample.description + sample.unavailable);
    }
    request.index = 40;
    Check(!MakeDebugSample(config, request).ok(), "do not substitute another item for an excluded row");

    auto observed = DebugNodeTraceContract::Make("risk", config.loss_node_id, "Risk", "CoxLoss", "Loss",
                                                DebugTraceRole::Loss, {}, {}, "float32", "LocalDebug", "ok");
    observed.payload["prediction_shape"] = {12, 1};
    observed.payload["target_shape"] = {12, 2};
    const auto trace = DebugLossMetricExplainer{}.BuildTrace("risk", config, {}, {observed});
    const auto& rows = trace.payload.at("rows");
    Check(!rows[0].contains("class_count") && !rows[1].contains("class_count") &&
          rows[0]["expected_prediction_shape"] == observed.payload["prediction_shape"] &&
          rows[0]["expected_target_shape"] == observed.payload["target_shape"] &&
          !rows[0]["why_misleading"].empty(), "explain duration and event for the observed batch, without classes");
}

void CheckRiskGradients() {
    using namespace cyxwiz;
    using T = gui::NodeType;
    // One linear score, so a deliberately zero input cuts the weight
    // derivative even though there are real comparisons in the batch.
    TrainingConfiguration linear;
    linear.preprocessing_domain = PreprocessingDomain::Tabular;
    linear.input_size = linear.output_size = 1;
    linear.loss_type = T::CoxLoss;
    linear.target.value_kind = TargetValueKind::TimeToEvent;
    linear.optimizer_type = T::Adam;
    linear.learning_rate = 0.01f;
    CompiledLayer layer;
    layer.type = T::Dense;
    layer.name = "Risk";
    layer.node_id = 21;
    layer.units = 1;
    layer.input_shape = layer.output_shape = {1};
    linear.layers.push_back(layer);
    auto run = [&](std::vector<float> x, std::vector<float> targets, bool penalty = false) {
        linear.regularization_l2 = penalty ? 0.1f : 0.0f;
        DebugExecutor executor(linear);
        executor.SetInputSample(Tensor({x.size(), 1}, x.data(), DataType::Float32),
                                Tensor({x.size(), 2}, targets.data(), DataType::Float32), "observed rows");
        auto result = executor.Run();
        Check(result.success && result.loss_finite, "risk step completes: " + result.failure_summary);
        return result;
    };
    auto zero_warning = [](const DebugResult& result) {
        return std::any_of(result.issues.begin(), result.issues.end(), [](const auto& issue) {
            return issue.level == IssueLevel::Warning && issue.message.find("gradient") != std::string::npos;
        });
    };
    const auto valid = run({1, 2}, {1, 1, 2, 0});
    Check(valid.loss_batch.unavailable.empty() && valid.loss_batch.events == 1 && !zero_warning(valid) &&
          std::any_of(valid.grad_norms.begin(), valid.grad_norms.end(), [](const auto& g) { return g.score_shift; }) &&
          std::any_of(valid.grad_norms.begin(), valid.grad_norms.end(), [](const auto& g) {
              return !g.score_shift && g.l2_norm > 0 && !g.penalty_only;
          }), "valid comparisons give a weight gradient and distinguish the common bias");
    Check(run({1, 2}, {3, 1, 3, 0}).loss_batch.unavailable.empty(), "tied times share a Breslow risk set");
    for (const auto& result : {run({1}, {1, 1}), run({1, 2}, {1, 0, 2, 0}), run({1, 2}, {1, 0, 2, 1})}) {
        Check(!result.loss_batch.unavailable.empty() && !zero_warning(result),
              "singletons, no events and an isolated final event cannot diagnose a dead layer");
    }
    const auto blocked = run({0, 0}, {1, 1, 2, 0}, true);
    Check(zero_warning(blocked) &&
          std::any_of(blocked.grad_norms.begin(), blocked.grad_norms.end(), [](const auto& g) {
              return g.penalty_only && g.is_zero && g.update_observed && g.update_l2_norm > 0;
          }), "retain a zero data-gradient warning when only the penalty moves the weight");
    const auto missing = DebugExecutor(linear).Run();
    Check(!missing.success && missing.grad_norms.empty() && missing.failure_summary.find("real rows") != std::string::npos,
          "do not fabricate rows for a comparison");
}

void CheckCompile() {
    using T = gui::NodeType;
    using L = cyxwiz::IssueLevel;
    {
        Graph g;
        const auto config = Compile("tte_ok", Table(Times(), Events()), "event", T::CoxLoss, 1, false, &g);
        Check(config.is_valid, "a Cox Loss with a time and an event column compiles" + IssuesText(config));
        Check(config.target.value_kind == cyxwiz::TargetValueKind::TimeToEvent, "the target is time to event");
        Check(cyxwiz::UsesTimeToEventTargets(config) && cyxwiz::UsesValueTargets(config) &&
                  !cyxwiz::UsesContinuousTargetMetrics(config),
              "a time-to-event run reads value targets, and no MAE");
        Check(config.target.event_column == "event", "the event column is carried");
        const auto columns = cyxwiz::TrainingTargetColumns(config, "time");
        Check(columns == std::vector<std::string>({"time", "event"}), "the target columns are (time, event)");
        Check(config.input_size == 2, "the inputs leave out the time and the event (x0, x1)");
        const auto transform = cyxwiz::BuildRoleTransform(config, nullptr);
        Check(transform.target_width == 2 && transform.event_column == "event" &&
                  transform.form == cyxwiz::TargetForm::Float,
              "the role transform reads two Float targets, the second the event column");
        const auto* info = Find(config, L::Info, "Time-to-event target");
        Check(info && info->message.find("26 events") != std::string::npos &&
                  info->message.find("14 censored (35%)") != std::string::npos,
              "Compile says what the target holds" + IssuesText(config));
        Check(info && info->node_id == g.data, "on the Data Input");
    }
    {
        Graph g;
        const auto config = Compile("tte_no_event", Table(Times(), Events()), "", T::CoxLoss, 1, false, &g);
        const auto* issue = Find(config, L::Error, "needs an event column");
        Check(!config.is_valid && issue && issue->node_id == g.data &&
                  issue->message.find("Event column") != std::string::npos,
              "a Cox Loss without an event column is refused on the Data Input, naming the field" +
                  IssuesText(config));
    }
    {
        std::vector<double> times = Times();
        times[5] = 0.0;
        times[9] = -2.0;
        const auto config = Compile("tte_bad_time", Table(times, Events()), "event", T::CoxLoss);
        Check(!config.is_valid && Find(config, L::Error, "not a number above 0"),
              "a time of 0 or below is refused" + IssuesText(config));
    }
    {
        std::vector<double> events = Events();
        events[3] = 2.0;
        events[6] = 2.0;
        events[7] = 3.0;
        const auto config = Compile("tte_bad_event", Table(Times(), events), "event", T::CoxLoss);
        const auto* issue = Find(config, L::Error, "values other than 0 and 1");
        Check(!config.is_valid && issue && issue->message.find("2 (2 rows)") != std::string::npos &&
                  issue->message.find("3 (1 row)") != std::string::npos,
              "an event other than 0 / 1 is refused, naming the values and their rows" + IssuesText(config));
    }
    {
        const auto config =
            Compile("tte_censored", Table(Times(), std::vector<double>(40, 0.0)), "event", T::CoxLoss);
        Check(!config.is_valid && Find(config, L::Error, "no event (1)"),
              "a table with no event is refused" + IssuesText(config));
    }
    {
        const auto config = Compile("tte_missing_column", Table(Times(), Events()), "status", T::CoxLoss);
        Check(!config.is_valid && Find(config, L::Error, "Event column 'status' is not in"),
              "an event column the table lacks is refused" + IssuesText(config));
    }
    {
        const auto config = Compile("tte_wide", Table(Times(), Events()), "event", T::CoxLoss, 3);
        Check(!config.is_valid && Find(config, L::Error, "set the last layer's units to 1"),
              "a model with 3 outputs is refused: one log risk per row" + IssuesText(config));
    }
    {
        const auto config = Compile("tte_two_losses", Table(Times(), Events()), "event", T::CoxLoss, 1, true);
        Check(!config.is_valid && Find(config, L::Error, "trains alone"),
              "a Cox Loss beside another loss is refused" + IssuesText(config));
    }
    {
        // No event column: the label is a plain regression label, as before.
        const auto config = Compile("tte_plain", Table(Times(), Events()), "", T::MSELoss);
        Check(config.is_valid && config.target.value_kind == cyxwiz::TargetValueKind::Continuous &&
                  config.target.event_column.empty(),
              "MSE on the time with no event column is plain regression" + IssuesText(config));
    }
    {
        // An event column with another loss: a warning, and the label stays plain.
        const auto config = Compile("tte_ignored", Table(Times(), Events()), "event", T::MSELoss);
        Check(config.is_valid && Find(config, L::Warning, "read only by a time-to-event loss") &&
                  config.target.event_column.empty(),
              "an event column with MSE is a warning and is dropped" + IssuesText(config));
        // The event stays an input feature: the widths are those of no event column.
        const auto plain = Compile("tte_ignored_plain", Table(Times(), Events()), "", T::MSELoss);
        Check(config.input_size == 3 && config.input_size == plain.input_size && config.target.width == 1 &&
                  config.target.width == plain.target.width,
              "with MSE the event stays a feature (3 inputs: x0, x1, event; 1 target): inputs " +
                  std::to_string(config.input_size) + ", target " + std::to_string(config.target.width));
        auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset("tte_ignored");
        if (dataset) {
            cyxwiz::ArrowDatasetBatcher batcher(dataset, "time", 8, false);
            batcher.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
            batcher.Reset();
            const cyxwiz::Batch batch = batcher.GetNextBatch();
            Check(batch.data.Shape().size() == 2 && batch.data.Shape()[1] == 3 && batch.labels.Shape().size() >= 1 &&
                      (batch.labels.Shape().size() == 1 || batch.labels.Shape()[1] == 1),
                  "with MSE the batches carry the event among the features and the time alone as the target");
        }
    }
    {
        // Images and audio are not a table's rows: refused by name at Compile.
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(Table(Times(), Events()), "tte_not_a_table");
        for (const std::string category : {"image", "audio", "paired_speech"}) {
            Graph g = MakeGraph("tte_not_a_table", "event", gui::NodeType::CoxLoss, 1);
            g.Node(g.data).parameters["file_category"] = category;
            const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
            Check(!config.is_valid && Find(config, L::Error, "needs a table: time-to-event training reads one time"),
                  "a Cox Loss on " + category + " data is refused: it needs a table" + IssuesText(config));
        }
        {
            // Token sequences (a sequence batch contract) are not rows either.
            Graph g = MakeGraph("tte_not_a_table", "event", gui::NodeType::CoxLoss, 1);
            g.Node(g.data).parameters["task_type"] = "sequence";
            const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
            Check(config.sequence_batch.enabled && !config.is_valid &&
                      Find(config, L::Error, "holds token sequences"),
                  "a Cox Loss on token sequences is refused: it needs a table" + IssuesText(config));
        }
        {
            // Text whose steps make a table is read by row: not refused for that.
            Graph g = MakeGraph("tte_not_a_table", "event", gui::NodeType::CoxLoss, 1);
            g.Node(g.data).parameters["file_category"] = "text";
            const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
            Check(!config.sequence_batch.enabled && !Find(config, L::Error, "needs a table"),
                  "a text Data Input without token sequences is not refused as not a table" + IssuesText(config));
        }
    }
    {
        // The Data Split's event column wins over the Data Input's.
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(Table(Times(), Events()), "tte_split_override");
        Graph g = MakeGraph("tte_split_override", "status", gui::NodeType::CoxLoss, 1);
        g.Node(g.split).parameters["event_column"] = "event";
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        Check(config.is_valid && config.target.event_column == "event",
              "the Data Split's event column overrides the Data Input's" + IssuesText(config));
    }
}

// The Arrow batcher's targets: [B, 2] of (time, event), the columns kept out
// of the features; the strata read by row id.
void CheckBatcher() {
    const auto table = Table(Times(), Events());
    auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "tte_batches");
    const auto config = Compile("tte_batches", table, "event", gui::NodeType::CoxLoss);
    cyxwiz::ArrowDatasetBatcher batcher(dataset, "time", 8, false);
    batcher.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
    batcher.Reset();
    const cyxwiz::Batch next = batcher.GetNextBatch();
    const cyxwiz::Batch* batch = &next;
    Check(batch->size > 0, "the batcher gives a batch");
    if (batch->size == 0) return;
    const auto& shape = batch->labels.Shape();
    Check(shape.size() == 2 && shape[0] == batch->size && shape[1] == 2, "the targets are [B, 2]");
    Check(batch->data.Shape().size() == 2 && batch->data.Shape()[1] == 2,
          "the features leave out the time and the event (x0 and x1; the group is text)");
    const float* labels = batch->labels.ReadData<float>();
    bool matches = batch->row_ids.size() == batch->size;
    for (size_t i = 0; matches && i < batch->size; ++i) {
        const size_t row = static_cast<size_t>(batch->row_ids[i]);
        matches = std::abs(labels[2 * i] - static_cast<float>(Times()[row])) < 1e-5f &&
                  labels[2 * i + 1] == static_cast<float>(Events()[row]);
    }
    Check(matches, "each row's targets are its time and its event");

    std::vector<std::string> strata;
    std::string error;
    Check(batcher.ColumnTextAtRows("group", batch->row_ids, strata, error) && strata.size() == batch->size,
          "the strata column is read by row id: " + error);
    bool right = true;
    for (size_t i = 0; right && i < strata.size(); ++i)
        right = strata[i] == (batch->row_ids[i] % 2 == 0 ? "A" : "B");
    Check(right, "each row's stratum is its own");
    Check(!batcher.ColumnTextAtRows("nothing", batch->row_ids, strata, error) &&
              error.find("no column 'nothing'") != std::string::npos,
          "a column the table lacks is refused: " + error);
}

// The end-of-pass checks every source goes through, and the pass's C-index.
void CheckPassRows() {
    cyxwiz::ConcordanceCollector collector;
    const std::vector<float> risks = {3.0f, 2.0f, 1.0f, 0.5f};
    const std::vector<float> targets = {1.0f, 1.0f, 2.0f, 1.0f, 3.0f, 0.0f, 4.0f, 1.0f};
    collector.Add(cyxwiz::Tensor({4, 1}, risks.data(), cyxwiz::DataType::Float32),
                  cyxwiz::Tensor({4, 2}, targets.data(), cyxwiz::DataType::Float32), {0, 1, 2, 3});
    const std::vector<float> censored = {5.0f, 0.0f, 6.0f, 0.0f};
    const std::vector<float> two_risks = {0.1f, 0.2f};
    collector.Add(cyxwiz::Tensor({2, 1}, two_risks.data(), cyxwiz::DataType::Float32),
                  cyxwiz::Tensor({2, 2}, censored.data(), cyxwiz::DataType::Float32), {4, 5});
    const auto rows = collector.Read("test_time_to_event_target");
    Check(rows.times.size() == 6 && rows.batches == 2 && rows.batches_without_event == 1,
          "6 rows in 2 batches, one batch without an event");
    Check(rows.row_ids == std::vector<int64_t>({0, 1, 2, 3, 4, 5}), "the rows' ids are kept");
    Check(cyxwiz::TimeToEventRowsProblem(rows, "time", "event", "the training rows").empty(),
          "good rows have no problem");
    const auto scored = cyxwiz::ScorePassConcordance(rows, nullptr, "");
    Check(scored.result.index.has_value() && std::abs(*scored.result.index - 1.0) < 1e-12,
          "risks in time order score a C-index of 1");
    const auto unread = cyxwiz::ScorePassConcordance(rows, nullptr, "group");
    Check(!unread.note.empty() && !unread.result.stratified,
          "strata without a table to read: every row together, with a note");

    cyxwiz::ConcordanceCollector::Rows bad = rows;
    bad.times[2] = 0.0;
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows")
                  .find("not a number above 0") != std::string::npos,
          "a time of 0 is a problem");
    bad = rows;
    bad.events[1] = 2.0;
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows")
                  .find("other than 0 and 1") != std::string::npos,
          "an event of 2 is a problem");
    bad = rows;
    for (auto& e : bad.events) e = 0.0;
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows").empty(),
          "a pass without an event is not a problem (the rest of an epoch after a resume may hold none)");
    for (const double risk : {std::nan(""), std::numeric_limits<double>::infinity()}) {
        bad = rows;
        bad.risks[3] = risk;
        Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows")
                      .find("not a finite number") != std::string::npos,
              "a NaN or infinite log risk is refused, in words");
        bool threw = false;
        try {
            (void)cyxwiz::ConcordanceIndex(bad.times, bad.events, bad.risks);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        Check(threw, "the C-index never sorts a non-finite risk");
    }
}

// The time-to-event target from a Parquet file read a row group at a time:
// [B, 2] targets, the part's rows, numbers and text by row in any order, the
// up-front check of the Train part.
void CheckParquet() {
    const auto table = Table(Times(), Events());
    const auto config = Compile("tte_parquet_source", table, "event", gui::NodeType::CoxLoss);
    const auto path = std::filesystem::temp_directory_path() / "cyxwiz_time_to_event_rows.parquet";
    {
        auto out = arrow::io::FileOutputStream::Open(path.string());
        Check(out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 7).ok() &&
                  (*out)->Close().ok(),
              "the Parquet file (row groups of 7) is written");
    }
    auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "tte_parquet");
    Check(dataset && dataset->GetNumRowGroups() == 6, "the Parquet file opens with 6 row groups");
    if (!dataset) return;
    {
        cyxwiz::ParquetArrowBatcher batcher(dataset, "time", 8, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
        batcher.Reset();
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        const auto& shape = batch.labels.Shape();
        Check(batch.size > 0 && shape.size() == 2 && shape[1] == 2 && batch.row_ids.size() == batch.size,
              "Parquet targets are [B, 2]");
        if (batch.size > 0 && shape.size() == 2) {
            const float* labels = batch.labels.ReadData<float>();
            bool matches = true;
            for (size_t i = 0; matches && i < batch.size; ++i) {
                const auto row = static_cast<size_t>(batch.row_ids[i]);
                matches = std::abs(labels[2 * i] - static_cast<float>(Times()[row])) < 1e-5f &&
                          labels[2 * i + 1] == static_cast<float>(Events()[row]);
            }
            Check(matches, "each Parquet row's targets are its time and its event");
        }
        std::string error;
        const std::vector<double> part = VisitedTimes(batcher, error);
        Check(part.size() == 40 && part.front() == Times().front() && part.back() == Times().back(),
              "the part's rows are every row, a row group at a time: " + error);
        const std::vector<int64_t> scrambled = {39, 0, 22, 7, 13, 6, 30, 1};
        std::vector<double> times;
        std::vector<std::string> groups;
        Check(batcher.ColumnNumbersAtRows("time", scrambled, times, error) &&
                  batcher.ColumnTextAtRows("group", scrambled, groups, error),
              "numbers and text are read by row: " + error);
        bool right = times.size() == scrambled.size() && groups.size() == scrambled.size();
        for (size_t i = 0; right && i < scrambled.size(); ++i)
            right = times[i] == Times()[static_cast<size_t>(scrambled[i])] &&
                    groups[i] == (scrambled[i] % 2 == 0 ? "A" : "B");
        Check(right, "each row read is its own, across row groups, in the order asked");
        std::string summary;
        Check(cyxwiz::TimeToEventPartProblem(batcher, "time", "event", "the training rows", &summary).empty() &&
                  summary.find("26 events") != std::string::npos,
              "the Train part's rows are checked by row: " + summary);
    }
    {
        // The first 70% of the rows (its Train part) all censored.
        std::vector<double> events = Events();
        for (size_t i = 0; i < 28; ++i) events[i] = 0.0;
        const auto censored = Table(Times(), events);
        const auto censored_path = std::filesystem::temp_directory_path() / "cyxwiz_time_to_event_censored.parquet";
        auto out = arrow::io::FileOutputStream::Open(censored_path.string());
        Check(out.ok() && parquet::arrow::WriteTable(*censored, arrow::default_memory_pool(), *out, 7).ok() &&
                  (*out)->Close().ok(),
              "the censored Parquet file is written");
        auto censored_set = cyxwiz::ParquetBackedDataset::Open(censored_path.string(), "tte_parquet_censored");
        if (censored_set) {
            cyxwiz::ParquetArrowBatcher batcher(censored_set, "time", 8, false, 4.0f / 6.0f, true);
            const std::string problem = cyxwiz::TimeToEventPartProblem(batcher, "time", "event", "the training rows");
            Check(problem.find("holds no event (1) in the training rows") != std::string::npos,
                  "a Train part without an event is refused before the first batch: " + problem);
        }
        censored_set.reset();
        std::error_code ec;
        std::filesystem::remove(censored_path, ec);
    }
    dataset.reset();
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// A Parquet file split by rows (a row split) and by a partition column: the
// up-front check visits the rows the batcher serves, and only those; a part
// with a missing time, or a time that is not a number, is refused by name.
void CheckParquetParts() {
    std::string error;
    {
        const auto table = Table(Times(), Events());
        const auto config = Compile("tte_parquet_split", table, "event", gui::NodeType::CoxLoss);
        const auto path = WriteParquet(table, "cyxwiz_time_to_event_split");
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "tte_parquet_split");
        Check(dataset != nullptr, "the row-split Parquet file opens");
        if (dataset) {
            const auto split = cyxwiz::BuildParquetRowSplit(*dataset, "", {0.6, 0.2, 0.2}, true, 7, error);
            Check(split != nullptr, "the row split is built: " + error);
            if (split) {
                cyxwiz::ParquetArrowBatcher batcher(dataset, "time", 5, true, 1.0f, true);
                batcher.SetRowSplit(split);
                batcher.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
                const auto visited = RowsOfTimes(VisitedTimes(batcher, error));
                const auto items = batcher.TrainSourceItems();
                const auto served = ServedRows(batcher);
                Check(visited.size() == split->counts[0] && visited == served,
                      "a row split: the check visits the Train rows served (" + std::to_string(visited.size()) +
                          " visited, " + std::to_string(served.size()) + " served): " + error);
                bool listed = items && items->size() == visited.size();
                for (size_t i = 0; listed && i < visited.size(); ++i)
                    listed = static_cast<int64_t>((*items)[i]) == visited[i];
                Check(listed, "a row split: the Train items are the rows visited");
                std::string summary;
                const std::string problem =
                    cyxwiz::TimeToEventPartProblem(batcher, "time", "event", "the training rows", &summary);
                Check(problem.empty() && summary.find("events") != std::string::npos,
                      "a row split's Train part passes: " + problem + summary);
            }
        }
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    {
        // part = row % 3: part 0 holds every censored row (Events()).
        auto table = Table(Times(), Events());
        arrow::Int8Builder part;
        for (int i = 0; i < 40; ++i) (void)part.Append(static_cast<int8_t>(i % 3));
        std::shared_ptr<arrow::Array> parts;
        (void)part.Finish(&parts);
        table = *table->AddColumn(table->num_columns(), arrow::field("part", arrow::int8()),
                                  std::make_shared<arrow::ChunkedArray>(parts));
        const auto config = Compile("tte_parquet_partition", table, "event", gui::NodeType::CoxLoss);
        const auto path = WriteParquet(table, "cyxwiz_time_to_event_partition");
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "tte_parquet_partition");
        Check(dataset != nullptr, "the partitioned Parquet file opens");
        if (dataset) {
            for (const int value : {0, 1}) {
                cyxwiz::ParquetArrowBatcher batcher(dataset, "time", 5, false, 1.0f, true, "part", value);
                batcher.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
                const auto visited = RowsOfTimes(VisitedTimes(batcher, error));
                const auto served = ServedRows(batcher);
                bool in_part = visited.size() == (value == 0 ? 14u : 13u) && visited == served;
                for (const int64_t row : visited) in_part = in_part && row % 3 == value;
                Check(in_part, "a partition column: the check visits the part's rows served (part " +
                                   std::to_string(value) + ", " + std::to_string(visited.size()) + " rows): " + error);
                std::string summary;
                const std::string problem =
                    cyxwiz::TimeToEventPartProblem(batcher, "time", "event", "the training rows", &summary);
                if (value == 0)
                    Check(problem.find("holds no event (1) in the training rows") != std::string::npos,
                          "a partition of censored rows is refused: " + problem);
                else
                    Check(problem.empty() && summary.find("13 events") != std::string::npos,
                          "a partition with events passes: " + problem + summary);
            }
        }
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    {
        // A time with no value (a Parquet null) in the Train part.
        arrow::DoubleBuilder time;
        for (int i = 0; i < 40; ++i) (void)(i == 9 ? time.AppendNull() : time.Append(Times()[static_cast<size_t>(i)]));
        std::shared_ptr<arrow::Array> times;
        (void)time.Finish(&times);
        auto table = Table(Times(), Events());
        table = *table->SetColumn(table->schema()->GetFieldIndex("time"), arrow::field("time", arrow::float64()),
                                  std::make_shared<arrow::ChunkedArray>(times));
        const auto path = WriteParquet(table, "cyxwiz_time_to_event_null_time");
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "tte_parquet_null_time");
        if (dataset) {
            cyxwiz::ParquetArrowBatcher batcher(dataset, "time", 5, false, 1.0f, true);
            const std::string problem = cyxwiz::TimeToEventPartProblem(batcher, "time", "event", "the training rows");
            Check(problem.find("time column 'time' has 1 row in the training rows with no value") !=
                      std::string::npos,
                  "a missing time is refused before the first batch: " + problem);
        }
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    {
        // A time column of timestamps: not a number.
        arrow::TimestampBuilder time(arrow::timestamp(arrow::TimeUnit::SECOND), arrow::default_memory_pool());
        for (int i = 0; i < 40; ++i) (void)time.Append(1700000000 + i * 60);
        std::shared_ptr<arrow::Array> times;
        (void)time.Finish(&times);
        auto table = Table(Times(), Events());
        table = *table->SetColumn(table->schema()->GetFieldIndex("time"),
                                  arrow::field("time", arrow::timestamp(arrow::TimeUnit::SECOND)),
                                  std::make_shared<arrow::ChunkedArray>(times));
        const auto path = WriteParquet(table, "cyxwiz_time_to_event_timestamp");
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "tte_parquet_timestamp");
        if (dataset) {
            std::string problem;
            try {
                cyxwiz::ParquetArrowBatcher batcher(dataset, "time", 5, false, 1.0f, true);
                problem = cyxwiz::TimeToEventPartProblem(batcher, "time", "event", "the training rows");
            } catch (const std::exception& e) {
                problem = std::string("the batcher refused it: ") + e.what();
            }
            Check(problem.find("the time column 'time' holds timestamp") != std::string::npos,
                  "a time column that is not a number is refused by name: " + problem);
        }
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

// Strata read by row id stay with their rows over several shuffled batches
// through a prefetch worker: the pass's stratified C-index is the one of the
// rows in row order.
void CheckStrataThroughPrefetch() {
    const auto table = Table(Times(), Events());
    auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "tte_prefetch");
    const auto config = Compile("tte_prefetch", table, "event", gui::NodeType::CoxLoss);
    cyxwiz::ArrowDatasetBatcher source(dataset, "time", 7, true, 1.0f, true);
    source.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
    cyxwiz::PrefetchBatcher prefetch(source, 2, "tte_prefetch");
    const auto risk_of = [](int64_t row) { return std::sin(static_cast<double>(row) * 1.7) - 0.01 * row; };
    cyxwiz::ConcordanceCollector collector;
    prefetch.BeginEpoch(11);
    size_t batches = 0;
    bool first_in_order = true;
    while (!prefetch.IsEpochComplete()) {
        const cyxwiz::Batch batch = prefetch.GetNextBatch();
        if (!batch.IsValid()) break;
        std::vector<float> risks;
        for (const int64_t row : batch.row_ids) risks.push_back(static_cast<float>(risk_of(row)));
        if (batches == 0)
            for (size_t i = 0; i < batch.row_ids.size(); ++i)
                first_in_order = first_in_order && batch.row_ids[i] == static_cast<int64_t>(i);
        collector.Add(cyxwiz::Tensor({risks.size(), 1}, risks.data(), cyxwiz::DataType::Float32), batch.labels,
                      batch.row_ids);
        ++batches;
    }
    Check(batches == 6 && !first_in_order, "40 rows in 6 shuffled batches");
    const auto rows = collector.Read("test_time_to_event_target");
    const auto scored = cyxwiz::ScorePassConcordance(rows, &prefetch, "group");
    std::vector<double> risks;
    std::vector<std::string> strata;
    for (int64_t row = 0; row < 40; ++row) {
        risks.push_back(static_cast<double>(static_cast<float>(risk_of(row))));
        strata.push_back(row % 2 == 0 ? "A" : "B");
    }
    const auto expected = cyxwiz::ConcordanceIndex(Times(), Events(), risks, strata);
    Check(scored.note.empty() && scored.result.stratified && scored.result.index && expected.index &&
              std::abs(*scored.result.index - *expected.index) < 1e-12 && scored.result.strata.size() == 2 &&
              scored.result.strata[0].stratum == "A" && scored.result.strata[0].rows == 20,
          "the strata follow their rows through shuffled, prefetched batches: " +
              cyxwiz::DescribeConcordance(scored.result) + " vs " + cyxwiz::DescribeConcordance(expected));
    // The times come back in float64 from the table.
    auto copy = rows;
    copy.times.assign(copy.times.size(), 0.0);
    cyxwiz::ReadTimesInFloat64(copy, &prefetch, "time");
    bool same = copy.times.size() == 40;
    for (size_t i = 0; same && i < copy.times.size(); ++i)
        same = copy.times[i] == Times()[static_cast<size_t>(copy.row_ids[i])];
    Check(same, "the pass's times are read again from the table by row id");
}

struct Example {
    cyxwiz::TrainingConfiguration config;
    std::shared_ptr<cyxwiz::ArrowDataset> dataset;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

// The committed example (examples/cyxgraph/time_to_event) compiled: the plain
// graph, or another graph of the folder on the same rows.
std::optional<Example> LoadExample(const char* graph = "time_to_event.cyxgraph") {
    const std::filesystem::path folder = std::filesystem::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "time_to_event";
    std::ifstream in(folder / graph);
    std::stringstream text;
    text << in.rdbuf();
    cyxwiz::GraphDocument document;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(text.str(), document, error), "the example parses: " + error);
    auto file = arrow::io::ReadableFile::Open((folder / "time_to_event.csv").string());
    Check(file.ok(), "the example's rows open");
    if (!file.ok()) return std::nullopt;
    auto reader = arrow::csv::TableReader::Make(arrow::io::default_io_context(), *file,
                                                arrow::csv::ReadOptions::Defaults(),
                                                arrow::csv::ParseOptions::Defaults(),
                                                arrow::csv::ConvertOptions::Defaults());
    Check(reader.ok(), "the example's rows parse");
    if (!reader.ok()) return std::nullopt;
    auto table = (*reader)->Read();
    Check(table.ok(), "the example's rows read");
    if (!table.ok()) return std::nullopt;
    Example example;
    example.dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(*table, "time_to_event_rows");
    example.config = cyxwiz::GraphCompiler{}.Compile(document.nodes, document.links, true);
    Check(example.config.is_valid, "the example compiles" + IssuesText(example.config));
    if (!example.config.is_valid) return std::nullopt;
    example.nodes = document.nodes;
    example.links = document.links;
    return example;
}

// The committed example that keeps its cross-validation settings in the graph
// (time_to_event_cross_validation.cyxgraph): the Cross-Validation node sits
// between the rows and the Data Split and passes the rows on, so the graph
// trains as the plain example does, and its settings are the README's.
void CheckCrossValidationExample() {
    const auto plain = LoadExample();
    const auto kept = LoadExample("time_to_event_cross_validation.cyxgraph");
    if (!plain || !kept) return;
    Check(kept->config.epochs == plain->config.epochs && kept->config.batch_size == plain->config.batch_size &&
              kept->config.input_size == plain->config.input_size &&
              kept->config.target.event_column == plain->config.target.event_column &&
              kept->config.train_ratio == plain->config.train_ratio && kept->config.val_ratio == plain->config.val_ratio,
          "the example with a Cross-Validation node compiles to the plain example's training");
    const gui::MLNode* node = nullptr;
    int rows = -1, split = -1, count = 0;
    for (const auto& n : kept->nodes) {
        if (n.type == gui::NodeType::CrossValidationNode) {
            node = &n;
            ++count;
        }
        if (n.type == gui::NodeType::DataInput) rows = n.id;
        if (n.type == gui::NodeType::DataSplit) split = n.id;
    }
    Check(node && count == 1, "it has one Cross-Validation node");
    if (!node) return;
    bool fed = false, feeds = false;
    for (const auto& link : kept->links) {
        fed = fed || (link.from_node == rows && link.to_node == node->id);
        feeds = feeds || (link.from_node == node->id && link.to_node == split);
    }
    Check(fed && feeds, "the node sits between the rows and the Data Split");
    const auto setting = [node](const char* key) {
        const auto it = node->parameters.find(key);
        return it == node->parameters.end() ? std::string("(unset)") : it->second;
    };
    Check(setting("folds") == "5" && setting("repeats") == "1" && setting("stratified") == "true" &&
              setting("validation_part") == "auto" && setting("by_strata") == "true" && setting("strata_column").empty() &&
              setting("seed") == "42" && setting("results_table") == "cross_validation_results",
          "its settings are the README's: 5 folds that keep the event shares, the validation part of a time-to-event "
          "graph, the Cox Loss's strata, seed 42 (folds " +
              setting("folds") + ", seed " + setting("seed") + ", validation_part " + setting("validation_part") + ")");
}

// The committed example trained end to end: its README's figures.
void CheckExample() {
    const auto example = LoadExample();
    if (!example) return;
    const auto& config = example->config;
    const auto& dataset = example->dataset;
    const auto* summary = Find(config, cyxwiz::IssueLevel::Info, "Time-to-event target");
    Check(summary && summary->message.find("919 events") != std::string::npos &&
              summary->message.find("581 censored (39%)") != std::string::npos,
          "the README's summary line" + IssuesText(config));
    Check(config.input_size == 3, "the example's inputs are x1, x2 and x3");
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "duration"));
    cyxwiz::TrainingMetrics m;
    executor.Train(config.epochs, config.batch_size, nullptr, nullptr,
                   [&m](const cyxwiz::TrainingMetrics& done) { m = done; });
    Check(m.is_complete, "the example trains: " + m.status_message);
    std::cout << "example: validation C-index " << m.val_measure.text << ", best " << m.best_val_measure.value_or(-1.0f)
              << " at epoch " << m.best_measure_epoch << ", train C-index " << m.train_measure.text << ", test "
              << m.test_measure.text << ", batches without an event "
              << m.train_measure.Count("batches_without_event") << " of " << m.train_measure.Count("batches") << "\n";
    Check(m.measure && m.measure->key == cyxwiz::kCIndexKey && m.measure->judges_run && m.measure->higher_is_better,
          "the run is measured and judged by its C-index");
    const double val_c = m.val_measure.value.value_or(-1.0), test_c = m.test_measure.value.value_or(-1.0);
    Check(val_c > 0.65 && val_c < 0.85, "the validation C-index is near the true risk's 0.73");
    Check(test_c > 0.65 && test_c < 0.85, "the test C-index likewise");
    Check(m.val_measure.Count("strata") == 2 && m.val_measure.qualifier == "mean of 2 strata" &&
              m.val_measure.text.find("(A ") != std::string::npos,
          "the C-index is the mean of the two variants: " + m.val_measure.text);
    Check(m.best_measure_epoch > 0 && m.best_val_measure && *m.best_val_measure >= val_c - 1e-6,
          "the best epoch is the highest validation C-index");
    Check(m.train_measure.Count("batches") == 1 && m.train_measure.Count("batches_without_event") == 0,
          "one batch an epoch, with events");
    Check(m.train_measure.log_extra == ", batches without an event=0 of 1",
          "the epoch's log line ends with the batches without an event: " + m.train_measure.log_extra);
    Check(m.measure_history.size() == m.loss_history.size() && m.val_measure_history.size() == m.val_loss_history.size(),
          "a C-index an epoch");
    Check(m.accuracy_history.empty(), "no accuracy for a time-to-event run");

    // Run Test of the trained model on the test rows, in batches of 64 (the
    // Data Split's shuffle picked which rows they are; the test reads them in
    // table order): each test row's risk stays with its table row. The C-index read again from the table's own time,
    // event and variant at the reported rows is the test's.
    const cyxwiz::TrainedRun trained{executor.GetConfig(), executor.GetLabelPolicy()};
    const std::shared_ptr<cyxwiz::IExecutableModel> model(executor.ReleaseModel());
    cyxwiz::TestExecutor tester(config, dataset, "duration", cyxwiz::TestDatasetScope::ConfiguredTestSplit);
    tester.SetModel(model);
    tester.SetTrainedRun(trained);
    tester.Test(64);
    const cyxwiz::TestingMetrics t = tester.GetMetrics();
    Check(t.is_complete && t.time_to_event_mode && t.measure && t.test_measure.value,
          "Run Test of the example completes: " + t.status_message);
    const double t_c = t.test_measure.value.value_or(-1.0);
    Check(t.risks.size() == 225 && t.row_ids.size() == t.risks.size(),
          "a risk and a table row for each of the 225 test rows: " + std::to_string(t.risks.size()) + " risks, " +
              std::to_string(t.row_ids.size()) + " rows");
    const std::set<int64_t> distinct(t.row_ids.begin(), t.row_ids.end());
    Check(distinct.size() == t.row_ids.size() && t.row_ids.back() - t.row_ids.front() > 1000,
          "the test rows are distinct and spread over the table (the split's shuffle)");
    const auto table = dataset->GetArrowTable();
    const auto column = [&](const char* name) {
        auto whole = arrow::Concatenate(table->GetColumnByName(name)->chunks());
        return whole.ok() ? *whole : nullptr;
    };
    const auto durations = column("duration"), events = column("event"), variants = column("variant");
    Check(durations && events && variants, "the example's duration, event and variant columns");
    if (durations && events && variants && t.row_ids.size() == t.risks.size() && !t.risks.empty()) {
        std::vector<double> times, outcomes;
        std::vector<std::string> strata;
        for (const int64_t row : t.row_ids) {
            times.push_back(cyxwiz::ArrowNumberAt(*durations, row));
            outcomes.push_back(cyxwiz::ArrowNumberAt(*events, row));
            strata.push_back((*variants->GetScalar(row))->ToString());
        }
        const auto again = cyxwiz::ConcordanceIndex(times, outcomes, t.risks, strata);
        Check(again.index && std::abs(*again.index - t_c) < 1e-5,
              "the C-index read again at the reported rows is the test's: " + cyxwiz::DescribeConcordance(again) +
                  " vs " + t.test_measure.text);
        std::vector<double> reversed(t.risks.rbegin(), t.risks.rend());
        const auto shifted = cyxwiz::ConcordanceIndex(times, outcomes, reversed, strata);
        Check(shifted.index && std::abs(*shifted.index - t_c) > 0.05,
              "misaligned risks give another C-index (the check can fail)");
        std::cout << "Run Test of the example: " << t.test_measure.text << ", read again at its rows "
                  << cyxwiz::DescribeConcordance(again) << "\n";
    }
}

// The committed classic Cox model example run as a pipeline: the Train rows
// fitted, every row's risk, the coefficients pin, and its README's figures.
void CheckCoxModelExample() {
    const std::filesystem::path folder = std::filesystem::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "time_to_event";
    std::ifstream in(folder / "time_to_event_cox_model.cyxgraph");
    std::stringstream text;
    text << in.rdbuf();
    cyxwiz::GraphDocument document;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(text.str(), document, error), "the Cox example parses: " + error);
    int cox_id = -1;
    for (auto& node : document.nodes) {
        if (node.type == gui::NodeType::DataInput) node.parameters["file_path"] = (folder / "time_to_event.csv").string();
        if (node.type == gui::NodeType::CoxModel) {
            cox_id = node.id;
            node.parameters["model_path"] =
                (std::filesystem::temp_directory_path() / "cyxwiz_tte_cox_example.cyxclassic.json").string();
        }
    }
    Check(cox_id >= 0, "the Cox example has a Cox Model node");
    nlohmann::json pipeline;
    Check(cyxwiz::PipelineJsonFromGraph(document.nodes, document.links, pipeline, error), "the Cox example's pipeline: " + error);
    // As the editor runs a graph's data steps: the Data Split belongs to
    // training (it marks the steps' Train rows through "training_split").
    Check(pipeline.contains("training_split"), "the Data Split's policy rides with the steps");
    std::set<int> training_only;
    nlohmann::json steps = nlohmann::json::array(), step_links = nlohmann::json::array();
    for (const auto& node : document.nodes)
        if (cyxwiz::IsTrainingOnlyNode(node.type)) training_only.insert(node.id);
    for (auto& node : pipeline.at("nodes"))
        if (!training_only.count(node.at("id").get<int>())) steps.push_back(node);
    for (auto& link : pipeline.at("links"))
        if (!training_only.count(link.at("start_node").get<int>()) && !training_only.count(link.at("end_node").get<int>()))
            step_links.push_back(link);
    pipeline["nodes"] = steps;
    pipeline["links"] = step_links;
    cyxwiz::PipelineExecutor executor;
    Check(executor.ExecutePipeline(pipeline.dump()), "the Cox example runs: " + executor.GetLastError());
    const auto results = executor.NodeResults();
    const auto pins = executor.NodePinResults();
    const auto out = results.count(cox_id) ? cyxwiz::DataRegistry::Instance().GetArrowDataset(results.at(cox_id)) : nullptr;
    const auto table = out ? out->GetArrowTable() : nullptr;
    Check(table && table->num_rows() == 1500 && table->GetColumnByName("risk") &&
              table->GetColumnByName(cyxwiz::kSplitPartitionColumn),
          "the Cox example appends a risk to every row of the split table");
    if (!table) return;
    const auto numbers = [&](const std::string& column) {
        std::vector<double> values;
        const auto chunked = table->GetColumnByName(column);
        for (int64_t i = 0; i < table->num_rows(); ++i) {
            const auto scalar = chunked->GetScalar(i);
            const auto cast = scalar.ok() ? (*scalar)->CastTo(arrow::float64()) : arrow::Result<std::shared_ptr<arrow::Scalar>>();
            values.push_back(cast.ok() ? std::static_pointer_cast<arrow::DoubleScalar>(*cast)->value : NAN);
        }
        return values;
    };
    const auto risk = numbers("risk"), time = numbers("duration"), event = numbers("event"),
               part = numbers(cyxwiz::kSplitPartitionColumn);
    std::string figures;
    for (int p = 0; p < 3; ++p) {
        std::vector<double> t, e, r;
        for (size_t i = 0; i < risk.size(); ++i)
            if (part[i] == p) {
                t.push_back(time[i]);
                e.push_back(event[i]);
                r.push_back(risk[i]);
            }
        const auto c = cyxwiz::ConcordanceIndex(t, e, r);
        Check(c.index && *c.index > 0.68 && *c.index < 0.80, "each part's C-index is near the true risk's 0.73");
        figures += std::string(p == 0 ? "train " : p == 1 ? ", validation " : ", test ") + std::to_string(c.index.value_or(-1.0)) +
                   " (" + std::to_string(t.size()) + " rows)";
    }
    const auto facts = executor.GetNodeRunFacts();
    const std::string outcome = facts.count(cox_id) ? facts.at(cox_id).outcome : std::string();
    Check(outcome.rfind("Train C-index ", 0) == 0 && outcome.find("validation") != std::string::npos &&
              outcome.find("test") != std::string::npos,
          "the outcome line gives each part's C-index: " + outcome);
    const auto coefficients_name = pins.count({cox_id, 2}) ? pins.at({cox_id, 2}) : std::string();
    const auto coefficients = cyxwiz::DataRegistry::Instance().GetArrowDataset(coefficients_name);
    const auto coefficient_table = coefficients ? coefficients->GetArrowTable() : nullptr;
    Check(coefficient_table && coefficient_table->num_rows() == 3, "one coefficient row per feature");
    if (coefficient_table) {
        const auto value = [&](const char* column, int64_t row) {
            return std::static_pointer_cast<arrow::DoubleScalar>(*coefficient_table->GetColumnByName(column)->GetScalar(row))->value;
        };
        // True log risk 0.8 x1 - 0.5 x2; x3 is noise.
        Check(value("coefficient", 0) > 0.6 && value("coefficient", 0) < 1.0 && value("coefficient", 1) < -0.35 &&
                  value("coefficient", 1) > -0.7 && std::abs(value("coefficient", 2)) < 0.15,
              "the coefficients are near the true 0.8, -0.5 and 0");
        Check(value("p_value", 0) < 1e-6 && value("p_value", 1) < 1e-6 && value("p_value", 2) > 0.01,
              "x1 and x2 matter, x3 does not");
        char buf[200];
        std::snprintf(buf, sizeof(buf), "coefficients x1 %.3f (p %.2g), x2 %.3f (p %.2g), x3 %.3f (p %.2g)",
                      value("coefficient", 0), value("p_value", 0), value("coefficient", 1), value("p_value", 1),
                      value("coefficient", 2), value("p_value", 2));
        figures += std::string("; ") + buf;
    }
    std::cout << "Cox example: " << outcome << "\n  C-index " << figures << "\n";
    executor.ReleaseAll();

    // Without the Data Split the node fits every row: lifelines 0.30.3's
    // CoxPHFitter on the example's CSV gives coefficients 0.850348, -0.520091,
    // 0.037546 (standard errors 0.038473, 0.035449, 0.034020) and C-index
    // 0.732449 (the README's figures). The features pass through 32-bit
    // numbers (4 decimals in the file), so within 1e-5.
    nlohmann::json whole = pipeline;
    whole.erase("training_split");
    cyxwiz::PipelineExecutor every_row;
    Check(every_row.ExecutePipeline(whole.dump()), "the Cox example runs without its split: " + every_row.GetLastError());
    const auto whole_pins = every_row.NodePinResults();
    const auto whole_coefficients = whole_pins.count({cox_id, 2})
                                        ? cyxwiz::DataRegistry::Instance().GetArrowDataset(whole_pins.at({cox_id, 2}))
                                        : nullptr;
    const auto whole_table = whole_coefficients ? whole_coefficients->GetArrowTable() : nullptr;
    Check(whole_table && whole_table->num_rows() == 3, "every row: one coefficient row per feature");
    if (whole_table) {
        const auto value = [&](const char* column, int64_t row) {
            return std::static_pointer_cast<arrow::DoubleScalar>(*whole_table->GetColumnByName(column)->GetScalar(row))->value;
        };
        const double coef[3] = {0.850348, -0.520091, 0.037546}, se[3] = {0.038473, 0.035449, 0.034020};
        double worst = 0.0;
        for (int64_t k = 0; k < 3; ++k) {
            worst = (std::max)(worst, std::abs(value("coefficient", k) - coef[k]));
            worst = (std::max)(worst, std::abs(value("standard_error", k) - se[k]));
        }
        Check(worst < 1e-5, "every row: lifelines' coefficients and standard errors, worst " + std::to_string(worst));
        const auto facts_whole = every_row.GetNodeRunFacts();
        const std::string whole_outcome = facts_whole.count(cox_id) ? facts_whole.at(cox_id).outcome : std::string();
        Check(whole_outcome.rfind("C-index 0.732 (1,500 rows)", 0) == 0, "every row: lifelines' C-index 0.732: " + whole_outcome);
        std::cout << "Cox example on every row: " << whole_outcome << ", worst difference from lifelines " << worst << "\n";
    }
    every_row.ReleaseAll();
    std::error_code ignored;
    std::filesystem::remove(std::filesystem::temp_directory_path() / "cyxwiz_tte_cox_example.cyxclassic.json", ignored);
}

std::map<std::string, std::vector<float>> Weights(cyxwiz::SequentialModel* model) {
    std::map<std::string, std::vector<float>> out;
    if (!model) return out;
    for (const auto& [name, tensor] : model->GetParameters()) {
        const float* values = tensor.ReadData<float>();
        out[name] = std::vector<float>(values, values + tensor.NumElements());
    }
    return out;
}

// The best epoch by validation C-index through checkpoints: the straight run
// restores the epoch of its highest validation C-index; a run stopped after
// that epoch and resumed finds the same best (best_val_c_index in the resume
// state) and ends on the same weights; a resume checkpoint written without
// best_val_c_index (an older Engine) still resumes.
void CheckBestAcrossResume() {
    auto example = LoadExample();
    if (!example) return;
    auto config = example->config;
    // A fast learning rate: the validation C-index peaks, then falls, and
    // early stopping ends the run after it.
    config.epochs = 30;
    config.learning_rate = 0.05f;
    config.save_best_checkpoint = true;
    config.early_stopping_patience = 4;
    const auto work = std::filesystem::temp_directory_path() / "cyxwiz_time_to_event_resume";
    std::error_code ec;
    std::filesystem::remove_all(work, ec);
    {
        // A file in place of a run directory makes the best checkpoint unwritable.
        std::filesystem::create_directories(work);
        const auto blocked = work / "not-a-directory";
        std::ofstream(blocked) << "fixture";
        cyxwiz::TrainingExecutor failed_save(config, cyxwiz::RunBatchers::Table(example->dataset, "duration"));
        failed_save.SetRunFolder(blocked);
        failed_save.Train(1, config.batch_size, nullptr, nullptr, nullptr);
        const auto m = failed_save.GetMetrics();
        Check(m.is_complete && m.val_measure.value && m.best_measure_epoch == 0 &&
                  !m.best_val_measure && m.restored_checkpoint_epoch == 0,
              "an unwritten best checkpoint is never reported as kept");
    }
    cyxwiz::TrainingExecutor straight(config, cyxwiz::RunBatchers::Table(example->dataset, "duration"));
    straight.SetRunFolder(work / "straight");
    straight.EnableResumeCheckpoints({"tte-straight"}, 100);
    cyxwiz::TrainingMetrics c;
    int reported_epoch = 0;
    float reported_best = -1.f;
    straight.Train(config.epochs, config.batch_size, nullptr,
        [&](int epoch, float, float, float, float, float) {
            const auto live = straight.GetLiveMetrics();
            if (live.val_measure.value && static_cast<float>(*live.val_measure.value) > reported_best) {
                reported_epoch = epoch;
                reported_best = static_cast<float>(*live.val_measure.value);
            }
            Check(live.best_measure_epoch == reported_epoch && live.best_val_measure == reported_best,
                  "the dashboard sees this epoch's committed selection, including a new best on the final epoch");
        },
        [&](const cyxwiz::TrainingMetrics& m) { c = m; });
    const int best = c.restored_checkpoint_epoch;
    const auto recorded = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    Check(recorded.latest_loss == c.train_loss && recorded.latest_epoch == c.last_executed_epoch,
          "held-out evaluation must not replace the last training loss or epoch");
    const auto& scores = recorded.scores;
    Check(scores.kind == cyxwiz::RunMetric::Concordance && scores.train.value == std::optional<float>(c.train_measure.value) &&
              scores.validation.value == std::optional<float>(c.val_measure.value) && scores.best.epoch == best &&
              scores.best.value == c.best_val_measure && scores.restored.value == c.best_val_measure &&
              scores.test.value == std::optional<float>(c.test_measure.value) && scores.test.samples == c.test_sample_count &&
              scores.restored.step == c.restored_checkpoint_step,
          "typed train, validation, best, active model and test survive independently");
    const auto held = std::find_if(recorded.recent_events.begin(), recorded.recent_events.end(),
                                  [](const auto& event) { return event.stage == "HeldOutTestCompleted"; });
    Check(held != recorded.recent_events.end() && held->epoch == best,
          "held-out event must identify the evaluated checkpoint epoch");
    size_t argmax = 0;
    for (size_t i = 1; i < c.val_measure_history.size(); ++i)
        if (c.val_measure_history[i] > c.val_measure_history[argmax]) argmax = i;
    Check(best >= 1 && best == c.best_measure_epoch && best == static_cast<int>(argmax) + 1 &&
              c.best_val_measure == c.val_measure_history[argmax] && c.best_loss_epoch == 0,
          "the straight run restores its highest validation C-index (restored " + std::to_string(best) + ", best " +
              std::to_string(c.best_measure_epoch) + ", " + c.terminal_status + ")");
    // Stopped after the epoch past the best (or before the last epoch when
    // the best is the last): the resumed epochs are judged against the best
    // the resume state carries.
    const int split_after = std::min(best + 1, c.last_executed_epoch - 1);
    std::cout << "best across resume: best epoch " << best << " of " << c.last_executed_epoch << " ("
              << c.terminal_status << "), stopped after " << split_after << "\n";
    if (best < 1 || split_after < 1) return;
    // Its best checkpoint loaded for testing: the best epoch is the C-index's,
    // not the validation loss's.
    auto& manager = cyxwiz::TrainingManager::Instance();
    const auto loaded = manager.LoadCheckpointForEvaluation(
        straight.GetConfig(), nullptr, (work / "straight" / cyxwiz::TrainingBestCheckpointName(best)).string());
    Check(loaded.success, "the best checkpoint loads: " + loaded.error_message);
    if (loaded.success) {
        const auto shown = manager.GetActiveModelSnapshot().metrics;
        Check(shown->measure && shown->measure->key == cyxwiz::kCIndexKey && shown->best_measure_epoch == best &&
                  shown->best_loss_epoch == 0 && shown->best_val_measure == c.best_val_measure,
              "the loaded model names the run's best epoch by its C-index (epoch " +
                  std::to_string(shown->best_measure_epoch) + ", by the loss " + std::to_string(shown->best_loss_epoch) + ")");
    }
    manager.ClearTrainedModel();
    const auto straight_weights = Weights(straight.GetModel());
    {
        cyxwiz::TrainingExecutor first(config, cyxwiz::RunBatchers::Table(example->dataset, "duration"));
        first.SetRunFolder(work / "split");
        first.EnableResumeCheckpoints({"tte-split"}, 100);
        first.Train(split_after, config.batch_size, nullptr, nullptr, nullptr);
    }
    const auto resume_point = work / "split" / cyxwiz::TrainingResumeCheckpointName(split_after + 1, 0);
    cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(example->dataset, "duration"));
    resumed.EnableResumeCheckpoints({"tte-split"}, 100);
    resumed.SetResumeFrom(resume_point);
    cyxwiz::TrainingMetrics b;
    resumed.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { b = m; });
    const auto continued = cyxwiz::TrainingTraceCollector::Instance().Scores();
    Check(continued.best.value == c.best_val_measure && continued.restored.epoch == best &&
          continued.test.epoch == best && continued.train.epoch == b.last_executed_epoch,
          "a prior checkpoint survives resume independently of the latest epoch");
    Check(b.restored_checkpoint_epoch == best && b.best_measure_epoch == best &&
              b.best_val_measure == c.best_val_measure && b.terminal_status == c.terminal_status,
          "the resumed run keeps the first part's best C-index and restores it (restored " +
              std::to_string(b.restored_checkpoint_epoch) + ", " + b.terminal_status + ": " + b.terminal_reason + ")");
    Check(Weights(resumed.GetModel()) == straight_weights, "the resumed run ends on the straight run's weights");

    // The resume checkpoint as an older Engine wrote it: no best_val_c_index,
    // and no name of the measure (its C-index histories say it).
    const auto runtime_path = resume_point / "runtime.json";
    std::ifstream in(runtime_path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    in.close();
    auto runtime = nlohmann::json::parse(text.str(), nullptr, false);
    Check(runtime.is_object() && runtime["early_stopping"].contains("best_val_c_index"),
          "the resume state holds best_val_c_index");
    if (!runtime.is_object()) return;
    Check(runtime.value("measure", "") == "c_index" &&
              runtime["histories"]["c_index"].size() == static_cast<size_t>(split_after) &&
              runtime["histories"]["val_c_index"].size() == static_cast<size_t>(split_after),
          "the resume state holds the C-index an epoch under its own keys");
    runtime["early_stopping"].erase("best_val_c_index");
    runtime.erase("measure");
    std::ofstream(runtime_path, std::ios::binary | std::ios::trunc) << runtime.dump(2);
    std::string error;
    auto manifest = cyxwiz::LoadCheckpointManifestV2(resume_point, error);
    Check(manifest.has_value(), "the manifest loads: " + error);
    if (!manifest) return;
    for (auto& payload : manifest->payloads) {
        if (payload.kind != cyxwiz::CheckpointPayloadKind::RuntimeState) continue;
        payload.byte_size = std::filesystem::file_size(resume_point / payload.relative_path);
        (void)cyxwiz::Sha256File(resume_point / payload.relative_path, payload.sha256, error);
    }
    std::filesystem::remove(resume_point / "manifest.json", ec);
    Check(cyxwiz::SaveCheckpointManifestV2Atomic(resume_point, *manifest, error), "the manifest is written: " + error);
    cyxwiz::TrainingExecutor older(config, cyxwiz::RunBatchers::Table(example->dataset, "duration"));
    older.EnableResumeCheckpoints({"tte-split"}, 100);
    older.SetResumeFrom(resume_point);
    cyxwiz::TrainingMetrics o;
    older.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { o = m; });
    o = older.GetMetrics();
    Check(o.terminal_status != "failed" && o.best_measure_epoch >= split_after + 1,
          "a resume state without best_val_c_index resumes, judging from its next validation (" + o.terminal_status +
              ": " + o.terminal_reason + ")");
    Check(o.val_measure_history.size() == o.val_loss_history.size() &&
              o.val_measure_history.size() > static_cast<size_t>(split_after) &&
              o.val_measure_history.front() == c.val_measure_history.front(),
          "an older state's C-index epochs come back");
    std::filesystem::remove_all(work, ec);
}

// Times far from 0 (timestamps in seconds): the batches carry Float32, which
// ties 1e9 + 1 and 1e9 + 2; the C-index reads them again in float64 and
// matches lifelines (19/21 here). A time read again that is not a finite
// number keeps the batches' times.
void CheckFloat64Times() {
    std::vector<double> times, events = {1, 1, 0, 1, 1, 0, 1, 1};
    const std::vector<float> risks = {5.0f, 3.0f, 4.0f, 1.0f, 2.0f, 0.5f, 0.7f, 0.1f};
    for (int k = 1; k <= 8; ++k) times.push_back(1.0e9 + k);
    const auto table = Table(times, events);
    auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "tte_large_times");
    const auto config = Compile("tte_large_times", table, "event", gui::NodeType::CoxLoss);
    cyxwiz::ArrowDatasetBatcher batcher(dataset, "time", 8, false, 1.0f, true);
    batcher.SetRoleTransform(cyxwiz::BuildRoleTransform(config, nullptr));
    batcher.Reset();
    const cyxwiz::Batch batch = batcher.GetNextBatch();
    Check(batch.size == 8, "the 8 rows are one batch");
    if (batch.size != 8) return;
    std::vector<float> batch_risks;
    for (const int64_t row : batch.row_ids) batch_risks.push_back(risks[static_cast<size_t>(row)]);
    cyxwiz::ConcordanceCollector collector;
    collector.Add(cyxwiz::Tensor({8, 1}, batch_risks.data(), cyxwiz::DataType::Float32), batch.labels, batch.row_ids);
    const auto rows = collector.Read("test_time_to_event_target");
    const auto in_float32 = cyxwiz::ScorePassConcordance(rows, &batcher, "");
    auto again = rows;
    cyxwiz::ReadTimesInFloat64(again, &batcher, "time");
    const auto in_float64 = cyxwiz::ScorePassConcordance(again, &batcher, "");
    Check(in_float64.result.index && std::abs(*in_float64.result.index - 19.0 / 21.0) < 1e-12,
          "times read in float64 give lifelines' C-index 19/21: " + cyxwiz::DescribeConcordance(in_float64.result));
    Check(!in_float32.result.index || std::abs(*in_float32.result.index - 19.0 / 21.0) > 1e-3,
          "in Float32 the times tie (the re-read matters): " + cyxwiz::DescribeConcordance(in_float32.result));

    // A table whose row 3 has no time: the re-read is refused whole.
    arrow::DoubleBuilder time;
    for (int i = 0; i < 8; ++i) (void)(i == 3 ? time.AppendNull() : time.Append(times[static_cast<size_t>(i)]));
    std::shared_ptr<arrow::Array> holes;
    (void)time.Finish(&holes);
    auto broken = *table->SetColumn(table->schema()->GetFieldIndex("time"), arrow::field("time", arrow::float64()),
                                    std::make_shared<arrow::ChunkedArray>(holes));
    auto broken_set = cyxwiz::DataRegistry::Instance().RegisterArrowTable(broken, "tte_large_times_hole");
    cyxwiz::ArrowDatasetBatcher broken_batcher(broken_set, "time", 8, false, 1.0f, true);
    auto kept = rows;
    cyxwiz::ReadTimesInFloat64(kept, &broken_batcher, "time");
    Check(kept.times == rows.times, "a time read again that is not a number keeps the batches' times");
}

// A run resumed in the middle of an epoch whose remaining batches hold no
// event: the rest of that pass is scored (no comparable pair), not refused,
// and the run ends as the straight run does.
void CheckMidEpochResume() {
    std::vector<double> events = Events();
    for (size_t i = 16; i < 28; ++i) events[i] = 0.0;  // the Train part's second batch: all censored
    const auto table = Table(Times(), events);
    auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "tte_mid_epoch");
    Graph g = MakeGraph("tte_mid_epoch", "event", gui::NodeType::CoxLoss, 1);
    auto& split = g.Node(g.split).parameters;
    split["train_ratio"] = "0.7";
    split["val_ratio"] = "0.3";
    split["test_ratio"] = "0";
    split["shuffle"] = "false";
    split["stratified"] = "false";
    for (auto& node : g.nodes)
        if (node.type == gui::NodeType::DataLoader) node.parameters["shuffle"] = "false";
    auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Check(config.is_valid, "the mid-epoch table compiles" + IssuesText(config));
    if (!config.is_valid) return;
    config.epochs = 3;
    config.shuffle = false;
    const auto work = std::filesystem::temp_directory_path() / "cyxwiz_time_to_event_mid_epoch";
    std::error_code ec;
    std::filesystem::remove_all(work, ec);
    cyxwiz::TrainingExecutor straight(config, cyxwiz::RunBatchers::Table(dataset, "time"));
    straight.SetRunFolder(work);
    straight.EnableResumeCheckpoints({"tte-mid-epoch"}, 100, 1);
    straight.Train(config.epochs, config.batch_size, nullptr, nullptr, nullptr);
    const auto s = straight.GetMetrics();
    Check(s.terminal_status != "failed" && s.last_executed_epoch == 3,
          "the straight run trains: " + s.terminal_status + ": " + s.terminal_reason);
    const auto resume_point = work / cyxwiz::TrainingResumeCheckpointName(2, 1);
    Check(std::filesystem::exists(resume_point), "a checkpoint after the first batch of epoch 2 is kept");
    if (!std::filesystem::exists(resume_point)) return;
    cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, "time"));
    resumed.EnableResumeCheckpoints({"tte-mid-epoch"}, 100, 1);
    resumed.SetResumeFrom(resume_point);
    resumed.Train(config.epochs, config.batch_size, nullptr, nullptr, nullptr);
    const auto r = resumed.GetMetrics();
    Check(r.terminal_status == s.terminal_status && r.last_executed_epoch == 3 &&
              r.val_measure_history.size() == s.val_measure_history.size() && !r.val_measure_history.empty() &&
              r.val_measure_history.back() == s.val_measure_history.back() &&
              r.measure_history.size() == s.measure_history.size(),
          "the resumed run's last batches of epoch 2 hold no event and are scored, not refused (" + r.terminal_status +
              ": " + r.terminal_reason + "; validations " + std::to_string(r.val_measure_history.size()) + " vs " +
              std::to_string(s.val_measure_history.size()) + ", train C-index epochs " +
              std::to_string(r.measure_history.size()) + " vs " + std::to_string(s.measure_history.size()) + ")");
    Check(Weights(resumed.GetModel()) == Weights(straight.GetModel()), "the resumed run ends on the straight run's weights");
    std::filesystem::remove_all(work, ec);
}

// A regression and a classification run keep choosing their best epoch by
// the lowest validation loss, with no C-index.
void CheckOtherRunsUnchanged() {
    std::vector<double> classes;
    for (int i = 0; i < 40; ++i) classes.push_back(static_cast<double>(i % 2));
    auto table = Table(Times(), Events());
    auto cls = std::make_shared<arrow::DoubleBuilder>();
    (void)cls->AppendValues(classes);
    std::shared_ptr<arrow::Array> cls_array;
    (void)cls->Finish(&cls_array);
    table = *table->AddColumn(table->num_columns(), arrow::field("cls", arrow::float64()),
                              std::make_shared<arrow::ChunkedArray>(cls_array));
    struct Case {
        const char* name;
        gui::NodeType loss;
        size_t outputs;
        const char* label;
    };
    for (const Case& run : {Case{"regression", gui::NodeType::MSELoss, 1, "time"},
                            Case{"classification", gui::NodeType::CrossEntropyLoss, 2, "cls"}}) {
        const std::string name = std::string("tte_unchanged_") + run.name;
        auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, name);
        Graph g = MakeGraph(name, "", run.loss, run.outputs, false, run.label);
        auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        Check(config.is_valid, std::string(run.name) + " compiles" + IssuesText(config));
        if (!config.is_valid) continue;
        config.epochs = 8;
        config.save_best_checkpoint = true;
        config.early_stopping_patience = 0;
        const auto work = std::filesystem::temp_directory_path() / ("cyxwiz_" + name);
        std::error_code ec;
        std::filesystem::remove_all(work, ec);
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, run.label));
        executor.SetRunFolder(work);
        executor.EnableResumeCheckpoints({name}, 100);
        cyxwiz::TrainingMetrics m;
        executor.Train(config.epochs, config.batch_size, nullptr, nullptr,
                       [&](const cyxwiz::TrainingMetrics& done) { m = done; });
        const auto result = cyxwiz::TrainingTraceCollector::Instance().Scores();
        Check(result.best.epoch == m.restored_checkpoint_epoch &&
              result.best.loss == m.restored_checkpoint_val_loss &&
              (run.loss == gui::NodeType::MSELoss
                ? result.kind == cyxwiz::RunMetric::Regression && result.validation.value == m.val_mae &&
                      result.validation.rmse == m.val_rmse && result.test.rmse == m.test_rmse
                : result.kind == cyxwiz::RunMetric::Accuracy && result.validation.value == m.val_accuracy &&
                      result.test.value == m.test_accuracy),
              "metric type, validation and held-out values follow the compiled objective");
        size_t argmin = 0;
        for (size_t i = 1; i < m.val_loss_history.size(); ++i)
            if (m.val_loss_history[i] < m.val_loss_history[argmin]) argmin = i;
        Check(m.is_complete && !m.measure && m.best_measure_epoch == 0 && m.measure_history.empty() &&
                  m.val_measure_history.empty() && m.val_loss_history.size() == 8 &&
                  m.restored_checkpoint_epoch == static_cast<int>(argmin) + 1 &&
                  m.best_loss_epoch == m.restored_checkpoint_epoch,
              std::string(run.name) + ": the best is the lowest validation loss, epoch " + std::to_string(argmin + 1) +
                  " (restored " + std::to_string(m.restored_checkpoint_epoch) + ", " + m.status_message + ")");
        // Stopped after 4 epochs and resumed: the best epoch is known again
        // before the next validation, kept best checkpoint or not.
        for (const bool keeps_best : {true, false}) {
            config.save_best_checkpoint = keeps_best;
            const std::string split = name + (keeps_best ? "_kept" : "_not_kept");
            const auto folder = work / split;
            {
                cyxwiz::TrainingExecutor first(config, cyxwiz::RunBatchers::Table(dataset, run.label));
                first.SetRunFolder(folder);
                first.EnableResumeCheckpoints({split}, 100);
                first.Train(4, config.batch_size, nullptr, nullptr, nullptr);
            }
            cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, run.label));
            resumed.EnableResumeCheckpoints({split}, 100);
            resumed.SetResumeFrom(folder / cyxwiz::TrainingResumeCheckpointName(5, 0));
            int restored_best = -1;
            resumed.Train(config.epochs, config.batch_size,
                          [&](int, int, int, float, float) {
                              if (restored_best < 0) restored_best = resumed.GetLiveMetrics().best_loss_epoch;
                          },
                          nullptr, nullptr);
            const auto r = resumed.GetMetrics();
            const auto lowest = [&r](std::ptrdiff_t epochs) {
                const auto begin = r.val_loss_history.begin();
                return static_cast<int>(std::min_element(begin, begin + epochs) - begin) + 1;
            };
            const bool whole = r.resumed_after_epoch == 4 && r.val_loss_history.size() == 8;
            Check(whole && restored_best == lowest(4) && r.best_loss_epoch == lowest(8) && r.best_measure_epoch == 0,
                  split + ": a resumed run knows its best epoch (after the resume " + std::to_string(restored_best) +
                      ", at the end " + std::to_string(r.best_loss_epoch) + ", " + r.terminal_status + ": " +
                      r.terminal_reason + ")");
        }
        std::filesystem::remove_all(work, ec);
    }
}

// A Train part without an event stops the run before its first batch.
void CheckTrainingRefusedUpFront() {
    std::vector<double> events = Events();
    for (size_t i = 0; i < 28; ++i) events[i] = 0.0;
    const auto table = Table(Times(), events);
    auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "tte_train_censored");
    Graph g = MakeGraph("tte_train_censored", "event", gui::NodeType::CoxLoss, 1);
    auto& split = g.Node(g.split).parameters;
    split["train_ratio"] = "0.7";
    split["val_ratio"] = "0.3";
    split["test_ratio"] = "0";
    split["shuffle"] = "false";
    split["stratified"] = "false";
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Check(config.is_valid, "the table as a whole holds events: it compiles" + IssuesText(config));
    if (!config.is_valid) return;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "time"));
    executor.Train(config.epochs, config.batch_size, nullptr, nullptr, nullptr);
    const auto m = executor.GetMetrics();
    Check(m.terminal_status == "failed" && m.loss_history.empty() && m.last_executed_epoch == 0 &&
              m.terminal_reason.find("holds no event (1) in the training rows") != std::string::npos,
          "a Train part with no event stops before the first batch: " + m.terminal_status + ": " + m.terminal_reason);
}

// A Parquet file with a missing time in a validation row: the run stops
// before the first batch, naming the validation rows (not after an epoch,
// as "not a number above 0").
void CheckValidationRowsCheckedUpFront() {
    const auto table = Table(Times(), Events());
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "tte_val_hole");
    Graph g = MakeGraph("tte_val_hole", "event", gui::NodeType::CoxLoss, 1);
    auto& split = g.Node(g.split).parameters;
    split["train_ratio"] = "0.7";
    split["val_ratio"] = "0.3";
    split["test_ratio"] = "0";
    split["shuffle"] = "false";
    split["stratified"] = "false";
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Check(config.is_valid, "the table compiles" + IssuesText(config));
    if (!config.is_valid) return;
    arrow::DoubleBuilder time;
    for (int i = 0; i < 40; ++i) (void)(i == 33 ? time.AppendNull() : time.Append(Times()[static_cast<size_t>(i)]));
    std::shared_ptr<arrow::Array> times;
    (void)time.Finish(&times);
    const auto holed = *table->SetColumn(table->schema()->GetFieldIndex("time"), arrow::field("time", arrow::float64()),
                                         std::make_shared<arrow::ChunkedArray>(times));
    const auto path = WriteParquet(holed, "cyxwiz_time_to_event_val_hole");
    auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "tte_val_hole_parquet");
    Check(dataset != nullptr, "the Parquet file with a hole opens");
    if (dataset) {
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "time"));
        executor.Train(config.epochs, config.batch_size, nullptr, nullptr, nullptr);
        const auto m = executor.GetMetrics();
        Check(m.terminal_status == "failed" && m.loss_history.empty() && m.last_executed_epoch == 0 &&
                  m.terminal_reason.find("time column 'time' has 1 row in the validation rows with no value") !=
                      std::string::npos,
              "a missing time in a validation row stops the run before the first batch: " + m.terminal_status + ": " +
                  m.terminal_reason);
    }
    dataset.reset();
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
    CheckLocalRisk();
    CheckRiskGradients();
    if (argc == 2 && std::string(argv[1]) == "--local-debug") return failures ? 1 : 0;
    CheckCompile();
    CheckBatcher();
    CheckPassRows();
    CheckParquet();
    CheckParquetParts();
    CheckStrataThroughPrefetch();
    CheckExample();
    CheckCrossValidationExample();
    CheckCoxModelExample();
    CheckBestAcrossResume();
    CheckFloat64Times();
    CheckMidEpochResume();
    CheckOtherRunsUnchanged();
    CheckTrainingRefusedUpFront();
    CheckValidationRowsCheckedUpFront();
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "test_time_to_event_target passed\n";
    return 0;
}
