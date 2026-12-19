// Time to event (TOFIX269 269.1): the target a graph with a Cox Loss compiles
// to, its compile checks, the batchers' [B, 2] (time, event) targets, the
// end-of-pass row checks and the strata read by row; engine vs engine. The
// Cox Loss's maths and the C-index are checked against PyTorch and lifelines
// in test_computation_truth_time_to_event.

#include "../src/core/arrow_dataset.h"
#include "../src/core/concordance_collector.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/training_executor.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/role_transform.h"
#include "../src/core/time_to_event_target.h"
#include "computation_truth/test_device_selection.h"
#include "oracle/training_oracle_test.h"

#include <arrow/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/file.h>
#include <cyxwiz/tensor.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <map>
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
                bool second = false) {
    Graph g;
    std::map<std::string, std::string> params{
        {"dataset_name", dataset}, {"label_column", "time"}, {"file_category", "tabular"}};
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

cyxwiz::TrainingConfiguration Compile(const std::string& name, const std::shared_ptr<arrow::Table>& table,
                                      const std::string& event, gui::NodeType loss, size_t outputs = 1,
                                      bool second = false, Graph* out = nullptr) {
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, name);
    Graph g = MakeGraph(name, event, loss, outputs, second);
    auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    if (out) *out = g;
    return config;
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
    Check(cyxwiz::TimeToEventRowsProblem(rows, "time", "event", "the training rows", true).empty(),
          "good rows have no problem");
    const auto scored = cyxwiz::ScorePassConcordance(rows, nullptr, "");
    Check(scored.result.index.has_value() && std::abs(*scored.result.index - 1.0) < 1e-12,
          "risks in time order score a C-index of 1");
    const auto unread = cyxwiz::ScorePassConcordance(rows, nullptr, "group");
    Check(!unread.note.empty() && !unread.result.stratified,
          "strata without a table to read: every row together, with a note");

    cyxwiz::ConcordanceCollector::Rows bad = rows;
    bad.times[2] = 0.0;
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows", true)
                  .find("not a number above 0") != std::string::npos,
          "a time of 0 is a problem");
    bad = rows;
    bad.events[1] = 2.0;
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows", true)
                  .find("other than 0 and 1") != std::string::npos,
          "an event of 2 is a problem");
    bad = rows;
    for (auto& e : bad.events) e = 0.0;
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the training rows", true)
                  .find("no event (1)") != std::string::npos,
          "training rows without an event are a problem");
    Check(cyxwiz::TimeToEventRowsProblem(bad, "time", "event", "the evaluated rows", false).empty(),
          "evaluated rows without an event are not");
}

// The committed example trained end to end (examples/cyxgraph/time_to_event):
// its README's figures.
void CheckExample() {
    const std::filesystem::path folder = std::filesystem::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "time_to_event";
    std::ifstream in(folder / "time_to_event.cyxgraph");
    std::stringstream text;
    text << in.rdbuf();
    cyxwiz::GraphDocument document;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(text.str(), document, error), "the example parses: " + error);
    auto file = arrow::io::ReadableFile::Open((folder / "time_to_event.csv").string());
    Check(file.ok(), "the example's rows open");
    if (!file.ok()) return;
    auto reader = arrow::csv::TableReader::Make(arrow::io::default_io_context(), *file,
                                                arrow::csv::ReadOptions::Defaults(),
                                                arrow::csv::ParseOptions::Defaults(),
                                                arrow::csv::ConvertOptions::Defaults());
    Check(reader.ok(), "the example's rows parse");
    if (!reader.ok()) return;
    auto table = (*reader)->Read();
    Check(table.ok(), "the example's rows read");
    if (!table.ok()) return;
    auto dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(*table, "time_to_event_rows");
    const auto config = cyxwiz::GraphCompiler{}.Compile(document.nodes, document.links, true);
    Check(config.is_valid, "the example compiles" + IssuesText(config));
    if (!config.is_valid) return;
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
    std::cout << "example: validation C-index " << m.val_c_index_text << ", best " << m.best_val_c_index
              << " at epoch " << m.best_c_index_epoch << ", train C-index " << m.train_c_index_text << ", test "
              << m.test_c_index_text << ", batches without an event " << m.train_batches_without_event << " of "
              << m.train_batches << "\n";
    Check(m.time_to_event_metrics, "the run reports time-to-event metrics");
    Check(m.val_c_index > 0.65f && m.val_c_index < 0.85f, "the validation C-index is near the true risk's 0.73");
    Check(m.test_c_index > 0.65f && m.test_c_index < 0.85f, "the test C-index likewise");
    Check(m.val_strata == 2 && m.val_c_index_text.find("(A ") != std::string::npos,
          "the C-index is the mean of the two variants: " + m.val_c_index_text);
    Check(m.best_c_index_epoch > 0 && m.best_val_c_index >= m.val_c_index - 1e-6f,
          "the best epoch is the highest validation C-index");
    Check(m.train_batches == 1 && m.train_batches_without_event == 0, "one batch an epoch, with events");
    Check(m.c_index_history.size() == m.loss_history.size() && m.val_c_index_history.size() == m.val_loss_history.size(),
          "a C-index an epoch");
    Check(m.accuracy_history.empty(), "no accuracy for a time-to-event run");
}

}  // namespace

int main() {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
    CheckCompile();
    CheckBatcher();
    CheckPassRows();
    CheckExample();
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "test_time_to_event_target passed\n";
    return 0;
}
