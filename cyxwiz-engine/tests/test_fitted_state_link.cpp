// Fitted state as a graph link (TOFIX253): a node that fits values in
// Fit + Transform hands them on its State output to a copy of it in
// Transform Only, as a classifier hands its Model to a predictor.
//
// Graph: the State pin moves with the Mode; the rules refuse rows on a State
// pin, State into a node of another kind, and State into a rows input, with
// the same words on the canvas and at Compile; a saved graph keeps the link.
// Run: the reference pair (Standard Scaler, Missing Value) fits on the
// training rows, saves at each run and the Transform Only copy on the test
// rows applies those values; a refit changes them; the run refuses what the
// canvas refuses; Transform Only with neither a State nor a file is not ready.
// The ten other nodes that fit do the same. Properties words it as the mock.

#include "../src/core/arrow_dataset.h"
#include "../src/core/data_registry.h"
#include "../src/core/fitted_state_link.h"
#include "../src/core/fitted_state_presentation.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/plot/boundary_fitted_steps.h"
#include "../src/core/plot/node_result_plan.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

using namespace cyxwiz;
namespace fs = std::filesystem;
using gui::NodeType;
using gui::PinType;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

const gui::NodePin* StatePin(const std::vector<gui::NodePin>& pins) {
    for (const auto& pin : pins)
        if (pin.type == PinType::State) return &pin;
    return nullptr;
}

int IndexOf(const std::vector<gui::NodePin>& pins, const gui::NodePin* pin) {
    for (size_t i = 0; i < pins.size(); ++i)
        if (&pins[i] == pin) return static_cast<int>(i);
    return -1;
}

const NodeType kFitCapable[] = {NodeType::StandardScaler, NodeType::MinMaxScaler,      NodeType::RobustScaler,
                                NodeType::MaxAbsScaler,   NodeType::QuantileTransform, NodeType::PowerTransform,
                                NodeType::PCANode,        NodeType::TruncatedSVD,      NodeType::Whitening,
                                NodeType::FillMissingValues, NodeType::CountVectorizer, NodeType::TFIDFVectorizer};

// Each fit-capable node starts in Fit + Transform with a State output at
// index 1; Transform Only moves it to input 1, back again on Fit + Transform.
void CheckPins() {
    int next_node = 1, next_pin = 1;
    for (const NodeType type : kFitCapable) {
        Check(IsFitCapableNode(type), "fit-capable: " + std::to_string(static_cast<int>(type)));
        gui::MLNode node = gui::CreateGraphNode(type, "n", next_node, next_pin);
        const std::string what = node.name + " (type " + std::to_string(static_cast<int>(type)) + ")";
        Check(!IsTransformOnly(node.parameters), what + ": starts in Fit + Transform");
        const gui::NodePin* out = StatePin(node.outputs);
        Check(out && IndexOf(node.outputs, out) == kStatePinIndex, what + ": State output at index 1");
        Check(!out->is_required, what + ": an unread State output is fine");
        Check(!StatePin(node.inputs), what + ": no State input while it fits");
        Check(SyncFittedStatePins(node, next_pin).empty(), what + ": nothing to move in Fit + Transform");

        const int output_id = out->id;
        node.parameters["operation_mode"] = "transform_only";
        const auto removed = SyncFittedStatePins(node, next_pin);
        Check(removed == std::vector<int>{output_id}, what + ": Transform Only removes the State output");
        const gui::NodePin* in = StatePin(node.inputs);
        Check(in && in->is_input && IndexOf(node.inputs, in) == kStatePinIndex, what + ": State input at index 1");
        Check(in->max_connections == gui::PIN_SINGLE, what + ": one State reaches it");
        Check(!StatePin(node.outputs), what + ": no State output in Transform Only");
        Check(in->description.find("Fit + Transform") != std::string::npos, what + ": the input says where State comes from");

        const int input_id = in->id;
        node.parameters["operation_mode"] = "fit_transform";
        Check(SyncFittedStatePins(node, next_pin) == std::vector<int>{input_id}, what + ": back to an output");
        Check(StatePin(node.outputs) && !StatePin(node.inputs), what + ": the State output is back");
    }
    int n = 1, p = 1;
    gui::MLNode svm = gui::CreateGraphNode(NodeType::SVMClassifier, "SVM", n, p);
    const size_t pins = svm.inputs.size() + svm.outputs.size();
    Check(!IsFitCapableNode(svm.type) && SyncFittedStatePins(svm, p).empty() &&
              svm.inputs.size() + svm.outputs.size() == pins,
          "other nodes keep their pins");
}

// The words, as the canvas and Compile give them.
void CheckRules() {
    const std::string data_into_state =
        StateLinkRefusal({NodeType::DataInput, PinType::Dataset}, {NodeType::StandardScaler, PinType::State});
    Check(data_into_state ==
              "State takes the fitted values of a Standard Scaler, not rows. Link the State output of the "
              "Standard Scaler that fits on the training rows.",
          "rows into State: " + data_into_state);
    const std::string other_kind =
        StateLinkRefusal({NodeType::StandardScaler, PinType::State}, {NodeType::FillMissingValues, PinType::State});
    Check(other_kind.find("State takes the fitted values of a Missing Value; this State holds a Standard Scaler's") == 0,
          "scaler State into Missing Value: " + other_kind);
    const std::string state_into_rows =
        StateLinkRefusal({NodeType::StandardScaler, PinType::State}, {NodeType::SVMClassifier, PinType::Dataset});
    Check(state_into_rows.find("The State output carries fitted values, not rows") == 0,
          "State into rows: " + state_into_rows);
    const std::string model_into_state =
        StateLinkRefusal({NodeType::SVMClassifier, PinType::Parameters}, {NodeType::StandardScaler, PinType::State});
    Check(model_into_state.find("not a model") != std::string::npos, "a Model into State: " + model_into_state);
    Check(StateLinkRefusal({NodeType::StandardScaler, PinType::State}, {NodeType::StandardScaler, PinType::State}).empty(),
          "State into the same kind's State input is fine");
    Check(StateLinkRefusal({NodeType::DataInput, PinType::Dataset}, {NodeType::StandardScaler, PinType::Dataset}).empty(),
          "rows into rows are not the State rules' business");
    Check(FittingNodeKind(NodeType::StandardScaler) == "Standard Scaler", "the kind is the node's name");
    Check(FittedValuesWords(NodeType::StandardScaler) == "mean and scale", "a scaler's State: its mean and scale");
    Check(FittedValuesWords(NodeType::TFIDFVectorizer) == "vocabulary and its IDF weights", "TF-IDF's State");
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1, next_pin = 1, next_link = 1;
    gui::MLNode& Add(NodeType type, const std::string& name, bool transform_only = false) {
        nodes.push_back(gui::CreateGraphNode(type, name, next_node, next_pin));
        if (transform_only) {
            nodes.back().parameters["operation_mode"] = "transform_only";
            SyncFittedStatePins(nodes.back(), next_pin);
        }
        return nodes.back();
    }
    void Link(int from, int from_index, int to, int to_index) {
        const auto find = [this](int id) -> gui::MLNode& {
            return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
        };
        links.push_back({next_link++, from, find(from).outputs.at(static_cast<size_t>(from_index)).id, to,
                         find(to).inputs.at(static_cast<size_t>(to_index)).id});
    }
};

// Compile refuses a saved link that breaks the rules, with the canvas's words.
void CheckCompile() {
    Graph g;
    const int train = g.Add(NodeType::DataInput, "Segments, training rows").id;
    const int test = g.Add(NodeType::DataInput, "Segments, test rows").id;
    const int fit = g.Add(NodeType::StandardScaler, "Standard Scaler").id;
    const int apply = g.Add(NodeType::StandardScaler, "Standard Scaler (test)", true).id;
    const int fill = g.Add(NodeType::FillMissingValues, "Missing Value (test)", true).id;
    g.Link(train, 0, fit, 0);
    g.Link(test, 0, apply, 0);
    g.Link(fit, 1, apply, 1);
    g.Link(test, 0, fill, 0);
    g.Link(fit, 1, fill, 1);
    Check(CheckFittedStateLinks(g.nodes, g.links).size() == 1, "one link breaks the rules: the scaler's State into Missing Value");

    g.links.erase(g.links.begin() + 2);  // the scaler's State into its test copy
    g.Link(test, 0, apply, 1);           // the test rows on the State pin
    const auto issues = CheckFittedStateLinks(g.nodes, g.links);
    Check(issues.size() == 2, "two links break the rules now");
    const bool rows_named = std::any_of(issues.begin(), issues.end(), [&](const StateLinkIssue& issue) {
        return issue.node_id == apply && issue.message.find("not rows") != std::string::npos;
    });
    Check(rows_named, "the rows on the State pin are named on the scaler (test)");

    GraphCompiler compiler;
    const auto config = compiler.Compile(g.nodes, g.links);
    const bool compiled_words = std::any_of(config.issues.begin(), config.issues.end(), [&](const ValidationIssue& issue) {
        return issue.level == IssueLevel::Error && issue.node_id == apply &&
               issue.message ==
                   "State takes the fitted values of a Standard Scaler, not rows. Link the State output of the "
                   "Standard Scaler that fits on the training rows.";
    });
    Check(compiled_words, "Compile gives the canvas's words for rows on a State pin");
}

// A saved graph keeps the State link: the Transform Only copy gets its State
// input before the links are read back by pin index.
void CheckSavedGraph() {
    const auto node = [](int id, NodeType type, const char* name, const char* mode) {
        nlohmann::json n{{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", nlohmann::json::object()}};
        if (mode) n["parameters"]["operation_mode"] = mode;
        return n;
    };
    nlohmann::json doc{{"version", "2.1"}, {"data_boundary_version", 2}};
    doc["nodes"] = nlohmann::json::array({node(1, NodeType::DataInput, "train", nullptr),
                                          node(2, NodeType::DataInput, "test", nullptr),
                                          node(3, NodeType::StandardScaler, "fit", "fit_transform"),
                                          node(4, NodeType::StandardScaler, "apply", "transform_only")});
    doc["links"] = nlohmann::json::array({{{"id", 1}, {"from_node", 1}, {"to_node", 3}, {"from_pin_index", 0}, {"to_pin_index", 0}},
                                          {{"id", 2}, {"from_node", 2}, {"to_node", 4}, {"from_pin_index", 0}, {"to_pin_index", 0}},
                                          {{"id", 3}, {"from_node", 3}, {"to_node", 4}, {"from_pin_index", 1}, {"to_pin_index", 1}}});
    GraphDocument loaded;
    std::string error;
    Check(ParseGraphDocument(doc.dump(), loaded, error), "the saved graph loads: " + error);
    Check(loaded.links.size() == 3, "all three links come back");
    const auto apply = std::find_if(loaded.nodes.begin(), loaded.nodes.end(), [](const gui::MLNode& n) { return n.id == 4; });
    Check(apply != loaded.nodes.end() && StateInputLinked(*apply, loaded.links), "the State link reaches the test copy's State input");
    Check(CheckFittedStateLinks(loaded.nodes, loaded.links).empty(), "the saved State link keeps the rules");
}
// Properties' Fitted state section, as the approved mock words it.
void CheckView() {
    namespace fv = fitted_state_view;
    Graph g;
    const int train = g.Add(NodeType::DataInput, "Segments, training rows").id;
    const int test = g.Add(NodeType::DataInput, "Segments, test rows").id;
    const int fit = g.Add(NodeType::StandardScaler, "Standard Scaler").id;
    const int apply = g.Add(NodeType::StandardScaler, "Standard Scaler (test)", true).id;
    const int alone = g.Add(NodeType::StandardScaler, "Standard Scaler (file)", true).id;
    g.Link(train, 0, fit, 0);
    g.Link(test, 0, apply, 0);
    g.Link(fit, 1, apply, 1);
    g.Link(test, 0, alone, 0);
    const auto node = [&](int id) -> const gui::MLNode* {
        for (const auto& n : g.nodes)
            if (n.id == id) return &n;
        return nullptr;
    };
    fv::StateSummary fitted{186, {"visits", "basket_size", "recency", "tenure", "spend"}, false};
    fv::Inputs in;
    in.nodes = &g.nodes;
    in.links = &g.links;
    in.last_state = [&](int id) -> std::optional<fv::StateSummary> {
        if (id == fit) return fitted;
        return std::nullopt;
    };

    in.node = node(fit);
    auto view = fv::Build(in);
    Check(view.applies && !view.transform_only && view.rows.size() == 3, "the training node: Fitted on, Saved, Used by");
    Check(view.rows[0].label == "Fitted on" && view.rows[0].text == "186 rows \xC2\xB7 5 columns", "Fitted on: " + view.rows[0].text);
    Check(view.rows[1].label == "Saved" && view.rows[1].text == "in the project, at each run", "Saved");
    Check(view.rows[2].label == "Used by" && view.rows[2].link_node == apply && view.rows[2].link_text == "Standard Scaler (test)",
          "Used by names the test copy");
    Check(view.note ==
              "Link the State output to a Standard Scaler in Transform Only mode to apply these values to other rows.",
          "the training node's note: " + view.note);
    Check(!view.show_state_file && view.not_ready.empty(), "no state file while it fits");

    in.node = node(apply);
    view = fv::Build(in);
    Check(view.transform_only && view.state_linked && !view.show_state_file, "the linked copy hides the state file");
    Check(view.rows.size() == 3 && view.rows[0].label == "From" && view.rows[0].link_node == fit &&
              view.rows[0].link_text == "Standard Scaler" && view.rows[0].after == " (State link)",
          "From: Standard Scaler (State link)");
    Check(view.rows[1].text == "186 rows \xC2\xB7 5 columns", "the linked copy shows what the State was fitted on");
    Check(view.rows[2].label == "Columns" && view.rows[2].text == "visits, basket_size, recency, tenure, spend", "Columns");
    Check(view.note ==
              "Applies the training rows' mean and scale; this node never fits. Unlink the State to use a state file "
              "instead.",
          "the linked copy's note: " + view.note);

    in.node = node(alone);
    view = fv::Build(in);
    Check(view.show_state_file && !view.state_linked, "unlinked: the state file row");
    Check(view.note ==
              "Link a State from a Standard Scaler that fits, or pick a state saved by another project or an earlier run.",
          "the unlinked note: " + view.note);
    Check(view.not_ready == "Not ready: Transform Only needs fitted values. Link a State, or pick a state file.",
          "Not ready without a link or a file");
    g.nodes[4].parameters["state_path"] = "train.cyxstate.json";
    view = fv::Build(in);
    Check(view.not_ready.empty(), "a state file makes it ready");
    // Fitted on: what the file named here holds, not the file the last run read.
    in.last_state = [&](int) -> std::optional<fv::StateSummary> { return fitted; };
    in.state_file = [](const std::string& path) -> std::optional<fv::StateSummary> {
        if (path == "train.cyxstate.json") return fv::StateSummary{50, {"visits", "spend"}, false};
        return std::nullopt;
    };
    view = fv::Build(in);
    Check(!view.rows.empty() && view.rows[0].text == "50 rows \xC2\xB7 2 columns",
          "the typed file's values: " + (view.rows.empty() ? std::string() : view.rows[0].text));

    in.node = node(train);
    Check(!fv::Build(in).applies, "nodes that do not fit have no Fitted state section");
    Check(fv::FittedOnText({1, {"a"}, false}) == "1 row \xC2\xB7 1 column", "one row, one column");
    Check(fv::FittedOnText({12000, {"a", "b", "c"}, true}) == "12,000 rows \xC2\xB7 3 terms", "a vocabulary counts terms");
}

std::string WriteFile(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    return path.string();
}

nlohmann::json InputNode(int id, const std::string& name, const std::string& path) {
    return {{"id", id}, {"type", "DataInput"}, {"name", name},
            {"parameters", {{"source_type", "file"}, {"file_path", path}, {"type", "csv"}, {"has_header", "true"},
                            {"delimiter", ","}, {"force_disk_backed", "false"}}}};
}

nlohmann::json StepNode(int id, const std::string& type, const std::string& name, bool transform_only,
                        std::map<std::string, std::string> parameters) {
    parameters["operation_mode"] = transform_only ? "transform_only" : "fit_transform";
    return {{"id", id}, {"type", type}, {"name", name}, {"parameters", parameters}};
}

nlohmann::json LinkJson(int from, int from_pin, int to, int to_pin) {
    return {{"start_node", from}, {"start_pin_index", from_pin}, {"end_node", to}, {"end_pin_index", to_pin}};
}

std::shared_ptr<arrow::Table> Result(PipelineExecutor& executor, int id) {
    const auto it = executor.NodeResults().find(id);
    Check(it != executor.NodeResults().end(), "node " + std::to_string(id) + " has a result");
    const auto dataset = DataRegistry::Instance().GetArrowDataset(it->second);
    Check(dataset && dataset->GetArrowTable(), "node " + std::to_string(id) + "'s result is in memory");
    return dataset->GetArrowTable();
}

std::vector<double> Column(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    std::vector<double> out;
    const auto column = table->GetColumnByName(name);
    Check(column != nullptr, "column '" + name + "' present");
    for (const auto& chunk : column->chunks())
        for (int64_t i = 0; i < chunk->length(); ++i)
            out.push_back(std::static_pointer_cast<arrow::DoubleScalar>(
                              *(*chunk->GetScalar(i))->CastTo(arrow::float64()))->value);
    return out;
}

void Expect(const std::vector<double>& got, const std::vector<double>& want, const std::string& what) {
    Check(got.size() == want.size(), what + ": row count " + std::to_string(got.size()));
    for (size_t i = 0; i < want.size(); ++i)
        Check(std::fabs(got[i] - want[i]) <= 1e-5 * std::max(1.0, std::fabs(want[i])),
              what + ": row " + std::to_string(i + 1) + " got " + std::to_string(got[i]) + ", want " +
                  std::to_string(want[i]));
}

// (x - mean) / population std of the training values, as scikit-learn's StandardScaler.
std::vector<double> Standardized(const std::vector<double>& train, const std::vector<double>& rows) {
    double mean = 0.0, var = 0.0;
    for (double v : train) mean += v;
    mean /= static_cast<double>(train.size());
    for (double v : train) var += (v - mean) * (v - mean);
    const double scale = std::sqrt(var / static_cast<double>(train.size()));
    std::vector<double> out;
    for (double v : rows) out.push_back((v - mean) / scale);
    return out;
}

// The reference pair, Standard Scaler and Missing Value: the copy on the test
// rows applies the training rows' values from its State link.
void CheckRun() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_fitted_state_link";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / "artifacts");
    const std::string train_csv = WriteFile(dir / "train.csv", "visits,spend\n1,10\n2,\n3,30\n6,40\n");
    const std::string test_csv = WriteFile(dir / "test.csv", "visits,spend\n10,100\n0,\n");

    // Train visits 1 2 3 6; spend 10 _ 30 40 (mean of the given: 80/3).
    nlohmann::json scale;
    scale["nodes"] = nlohmann::json::array(
        {InputNode(1, "Training rows", train_csv), InputNode(2, "Test rows", test_csv),
         StepNode(3, "StandardScaler", "Standard Scaler", false, {{"columns", "visits"}}),
         StepNode(4, "StandardScaler", "Standard Scaler (test)", true, {{"columns", "visits"}}),
         StepNode(5, "FillMissing", "Missing Value", false, {{"columns", "spend"}, {"strategy", "mean"}}),
         StepNode(6, "FillMissing", "Missing Value (test)", true, {{"columns", "spend"}, {"strategy", "mean"}})});
    scale["links"] = nlohmann::json::array({LinkJson(1, 0, 3, 0), LinkJson(2, 0, 4, 0), LinkJson(3, 1, 4, 1),
                                            LinkJson(1, 0, 5, 0), LinkJson(2, 0, 6, 0), LinkJson(5, 1, 6, 1)});
    PipelineExecutor executor;
    executor.SetArtifactRoot((dir / "artifacts").string());
    Check(executor.ExecutePipeline(scale.dump()), "the run with State links: " + executor.GetLastError());
    Expect(Column(Result(executor, 4), "visits"), Standardized({1, 2, 3, 6}, {10, 0}),
           "the test rows are scaled with the training rows' mean and scale");
    Expect(Column(Result(executor, 3), "visits"), Standardized({1, 2, 3, 6}, {1, 2, 3, 6}),
           "the training rows are scaled with their own");
    Expect(Column(Result(executor, 6), "spend"), {100.0, 80.0 / 3.0}, "the test rows' gap gets the training rows' mean");

    auto facts = executor.GetNodeRunFacts();
    const std::string saved = facts[3].fitted_state;
    const std::string fill_saved = facts[5].fitted_state;
    // A values file kept outside the run folders (a refit deletes the run's own).
    const fs::path fill_kept = dir / "spend_fill.cyxstate.json";
    fs::copy_file(fill_saved, fill_kept, fs::copy_options::overwrite_existing, ec);
    Check(!saved.empty() && fs::is_regular_file(saved), "the fitting scaler saved its values: '" + saved + "'");
    Check(fs::path(saved).generic_string().find("artifacts/preprocessing/") != std::string::npos,
          "the values are in the project's artifacts: " + saved);
    Check(facts[4].fitted_state == saved, "the test scaler applied the file its State link brought");
    Check(facts[6].fitted_state == facts[5].fitted_state && !facts[5].fitted_state.empty(),
          "the test Missing Value applied its source's values");
    Check(executor.ModelArtifacts().count(3) && executor.ModelArtifacts().at(3) == saved,
          "the State output carries the saved file");

    // The decision boundary's grid goes through the same step with the same
    // values (real units): visits scaled, spend left as it is. Missing Value
    // leaves a complete grid point as it is.
    {
        const std::vector<plot::BoundaryStep> steps{
            {NodeType::FillMissingValues, "Missing Value", {{"columns", "spend"}, {"strategy", "mean"}}, fill_saved},
            {NodeType::StandardScaler, "Standard Scaler", {{"columns", "visits"}}, saved}};
        plot::BoundaryMatrix seen;
        std::string error;
        plot::BoundaryStepRunner runner;
        const bool prepared = runner.Prepare(steps, {"visits", "spend"}, *Result(executor, 1), error);
        Check(prepared, "the steps set up: " + error);
        const bool applied = runner.Apply({{10, 5}, {0, 7}}, seen, error);
        Check(applied, "grid points through the scaler: " + error);
        Expect({seen[0][0], seen[1][0]}, Standardized({1, 2, 3, 6}, {10, 0}), "grid points get the training rows' scale");
        Expect({seen[0][1], seen[1][1]}, {5, 7}, "a column the scaler does not touch");
        const bool next = runner.Apply({{3, 1}}, seen, error);
        Check(next && seen.size() == 1, "the next chunk, on the same setup: " + error);
        Check(plot::StepKeepsRealUnits(NodeType::StandardScaler) && plot::StepKeepsRealUnits(NodeType::FillMissingValues) &&
                  !plot::StepKeepsRealUnits(NodeType::PCANode) && !plot::StepKeepsRealUnits(NodeType::QuantileTransform),
              "real units through shift-and-scale steps only");
        Check(plot::BoundaryStepsWords(steps) == "Missing Value, then Standard Scaler, fitted on the training rows", "the words");
    }

    // A scaler with empty Columns scales every numeric column, the label too:
    // its saved values cover a column the model does not read. The grid
    // holds that column at its median over the rows before the scaler, and
    // the model's two columns read as before.
    {
        const std::string labelled_csv =
            WriteFile(dir / "labelled.csv", "visits,spend,label\n1,10,0\n2,20,1\n3,30,0\n6,40,1\n");
        nlohmann::json all_numeric;
        all_numeric["nodes"] = nlohmann::json::array(
            {InputNode(1, "Training rows", labelled_csv), StepNode(3, "StandardScaler", "Standard Scaler", false, {})});
        all_numeric["links"] = nlohmann::json::array({LinkJson(1, 0, 3, 0)});
        PipelineExecutor labelled;
        labelled.SetArtifactRoot((dir / "artifacts_labelled").string());
        Check(labelled.ExecutePipeline(all_numeric.dump()), "a scaler over every numeric column: " + labelled.GetLastError());
        const std::string every = labelled.GetNodeRunFacts()[3].fitted_state;
        const std::vector<plot::BoundaryStep> steps{{NodeType::StandardScaler, "Standard Scaler", {}, every}};
        plot::BoundaryStepRunner runner;
        plot::BoundaryMatrix seen;
        std::string error;
        const bool prepared = runner.Prepare(steps, {"visits", "spend"}, *Result(labelled, 1), error);
        Check(prepared, "the label column held at its median: " + error);
        const bool applied = runner.Apply({{10, 25}}, seen, error);
        Check(applied, "grid points through a scaler that also scales the label: " + error);
        Expect({seen[0][0]}, Standardized({1, 2, 3, 6}, {10}), "visits in the training rows' scale");
        Expect({seen[0][1]}, Standardized({10, 20, 30, 40}, {25}), "spend in the training rows' scale");
        // The rows before it lack the label: no value to hold it at, said in words.
        arrow::DoubleBuilder visits, spend;
        std::shared_ptr<arrow::Array> visits_array, spend_array;
        Check(visits.AppendValues({1.0, 2.0}).ok() && visits.Finish(&visits_array).ok() &&
                  spend.AppendValues({10.0, 20.0}).ok() && spend.Finish(&spend_array).ok(),
              "rows without the label");
        const auto no_label = arrow::Table::Make(
            arrow::schema({arrow::field("visits", arrow::float64()), arrow::field("spend", arrow::float64())}),
            {visits_array, spend_array});
        plot::BoundaryStepRunner without;
        const bool refused = !without.Prepare(steps, {"visits", "spend"}, *no_label, error);
        Check(refused && error == "Standard Scaler also scales 'label', which the rows before it give no numbers for",
              "a saved column the rows do not have: " + error);
    }

    // Nothing changed: nothing fits again, the State keeps its file.
    Check(executor.ExecutePipeline(scale.dump()), "the run again: " + executor.GetLastError());
    Check(executor.ModelArtifacts().at(3) == saved, "an unchanged graph keeps its fitted values");

    // A refit (other training rows) saves new values, and the test copy uses them.
    WriteFile(dir / "train.csv", "visits,spend\n10,10\n20,20\n30,30\n60,40\n");
    Check(executor.ExecutePipeline(scale.dump()), "the run after the training rows changed: " + executor.GetLastError());
    facts = executor.GetNodeRunFacts();
    Check(facts[3].fitted_state != saved && fs::is_regular_file(facts[3].fitted_state),
          "a refit saves its values in a new file");
    // Each fitting node keeps only its latest file: the refit's replace the
    // first run's, whose run folder goes with them.
    Check(!fs::exists(saved) && !fs::exists(fill_saved) && !fs::exists(fs::path(saved).parent_path()),
          "the replaced values files and their run folder are deleted");
    Check(facts[4].fitted_state == facts[3].fitted_state, "the test copy applies the new values");
    Expect(Column(Result(executor, 4), "visits"), Standardized({10, 20, 30, 60}, {10, 0}),
           "the test rows follow the refit");

    // Properties reads the latest run's values, whichever run made them: here
    // this executor's, then another one's (a Plot's own run).
    Check(LatestFittedState(3, NodeType::StandardScaler) == facts[3].fitted_state, "the latest values: this run's");
    Check(LatestFittedState(4, NodeType::StandardScaler) == facts[3].fitted_state,
          "the test copy: the values it applied");
    Check(LatestFittedState(3, NodeType::FillMissingValues).empty(), "another kind of node with that id reads nothing");
    {
        PipelineExecutor other;
        other.SetArtifactRoot((dir / "artifacts").string());
        Check(other.ExecutePipeline(scale.dump()), "another run of the graph: " + other.GetLastError());
        const std::string latest = other.GetNodeRunFacts()[3].fitted_state;
        Check(latest != facts[3].fitted_state && LatestFittedState(3, NodeType::StandardScaler) == latest,
              "the other run's values are the latest");
        Check(!fs::exists(facts[3].fitted_state), "another run's refit replaces this run's file too");
        // A file something holds (a plot that reads it again) stays until it is let go.
        auto hold = HoldFittedStateFile(latest);
        Check(other.ExecutePipeline(scale.dump()), "the other run again");
        Check(other.ModelArtifacts().at(3) == latest, "nothing changed: no refit, the same file");
        PipelineExecutor third;
        third.SetArtifactRoot((dir / "artifacts").string());
        Check(third.ExecutePipeline(scale.dump()), "a third run: " + third.GetLastError());
        Check(fs::exists(latest), "a held file is kept after a refit replaced it");
        hold.reset();
        Check(!fs::exists(latest), "...and deleted when it is let go");
        ForgetLatestFittedStates();
        Check(LatestFittedState(3, NodeType::StandardScaler).empty(), "a new graph starts with none");
    }

    // The rules: rows on a State pin, and a scaler's State into a Missing Value.
    nlohmann::json rows_on_state = scale;
    rows_on_state["links"][2] = LinkJson(2, 0, 4, 1);
    rows_on_state["links"][1] = LinkJson(1, 0, 4, 0);
    PipelineExecutor refused;
    refused.SetArtifactRoot((dir / "artifacts").string());
    Check(!refused.ExecutePipeline(rows_on_state.dump()) &&
              refused.GetLastError().find("State takes the fitted values of a Standard Scaler, not rows") != std::string::npos,
          "rows on a State pin are refused: " + refused.GetLastError());
    nlohmann::json wrong_kind = scale;
    wrong_kind["links"][5] = LinkJson(3, 1, 6, 1);
    Check(!refused.ExecutePipeline(wrong_kind.dump()) &&
              refused.GetLastError().find("this State holds a Standard Scaler's") != std::string::npos,
          "a scaler's State into a Missing Value is refused: " + refused.GetLastError());

    // Transform Only with no State and no state file is not ready.
    nlohmann::json alone = scale;
    alone["links"].erase(5);
    Check(!refused.ExecutePipeline(alone.dump()) && refused.GetLastError().find("is not ready") != std::string::npos,
          "Transform Only without fitted values is not ready: " + refused.GetLastError());
    // ...and a state file from an earlier run is used when nothing is linked.
    alone["nodes"][5]["parameters"]["state_path"] = fill_kept.string();
    Check(refused.ExecutePipeline(alone.dump()), "a state file from an earlier run: " + refused.GetLastError());
    Expect(Column(Result(refused, 6), "spend"), {100.0, 80.0 / 3.0}, "the earlier run's fill value");
    fs::remove_all(dir, ec);
}

// A file the graph names as a State file is kept when a run of part of the
// graph (Run step, a Plot's own run) refits the node that saved it.
void CheckNamedFileKept() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_fitted_state_named";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / "artifacts");
    const std::string train_csv = WriteFile(dir / "train.csv", "visits\n1\n2\n3\n6\n");
    // What Run step on the scaler runs: its input and itself.
    nlohmann::json part;
    part["nodes"] = nlohmann::json::array(
        {InputNode(1, "Training rows", train_csv), StepNode(3, "StandardScaler", "Standard Scaler", false, {{"columns", "visits"}})});
    part["links"] = nlohmann::json::array({LinkJson(1, 0, 3, 0)});
    PipelineExecutor executor;
    executor.SetArtifactRoot((dir / "artifacts").string());
    Check(executor.ExecutePipeline(part.dump()), "the step's run: " + executor.GetLastError());
    const std::string first = executor.GetNodeRunFacts()[3].fitted_state;
    Check(fs::is_regular_file(first), "the step saved its values: '" + first + "'");
    // Elsewhere in the graph a Transform Only copy names that file.
    gui::MLNode named;
    named.id = 7;
    named.type = NodeType::StandardScaler;
    named.parameters = {{"state_path", first}};
    KeepNamedFittedStateFiles({named});
    WriteFile(dir / "train.csv", "visits\n10\n20\n30\n60\n");
    Check(executor.ExecutePipeline(part.dump()), "the step's run after its rows changed: " + executor.GetLastError());
    const std::string second = executor.GetNodeRunFacts()[3].fitted_state;
    Check(second != first && fs::is_regular_file(second), "the refit saved new values");
    Check(fs::is_regular_file(first), "a file the graph names is kept when a run of part of the graph replaces it");
    fs::remove_all(dir, ec);
}

// A named file is kept however its path is spelled: in another case
// (Windows), with a trailing space (the run trims it), relative to the
// working folder.
void CheckNamedSpellings() {
    const fs::path dir = fs::absolute(fs::temp_directory_path() / "cyxwiz_fitted_state_spelling");
    std::error_code ec;
    fs::remove_all(dir, ec);
    const fs::path pre = dir / "artifacts" / "preprocessing";
    for (const char* run : {"run1", "run2"}) fs::create_directories(pre / run);
    std::vector<std::string> old_files, new_files;
    for (const char* name : {"1_a.cyxstate.json", "2_b.cyxstate.json", "3_c.cyxstate.json", "4_d.cyxstate.json"}) {
        old_files.push_back(WriteFile(pre / "run1" / name, "{}"));
        new_files.push_back(WriteFile(pre / "run2" / name, "{}"));
    }
    EndFittedStateRun(BeginFittedStateRun((pre / "run1").string(), {}), old_files, {});
    gui::MLNode other_case, trailing_space, relative;
    std::string spelled = old_files[0];
#ifdef _WIN32
    std::transform(spelled.begin(), spelled.end(), spelled.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
#endif
    other_case.parameters["state_path"] = spelled;
    trailing_space.parameters["state_path"] = old_files[1] + "  ";
    relative.parameters["state_path"] = "artifacts/preprocessing/run1/3_c.cyxstate.json";
    const fs::path working = fs::current_path();
    fs::current_path(dir);
    KeepNamedFittedStateFiles({other_case, trailing_space, relative});
    fs::current_path(working);
    EndFittedStateRun(BeginFittedStateRun((pre / "run2").string(), {}), new_files, {});
    Check(fs::exists(old_files[0]), "a file named in another case is kept");
    Check(fs::exists(old_files[1]), "a file named with a trailing space is kept");
    Check(fs::exists(old_files[2]), "a file named relative to the working folder is kept");
    Check(!fs::exists(old_files[3]), "a file nothing names is replaced");
    fs::remove_all(dir, ec);
}

// A file a run takes from its kept results stays while that run goes on,
// even when another run replaces it meanwhile.
void CheckFileInUseKept() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_fitted_state_in_use";
    std::error_code ec;
    fs::remove_all(dir, ec);
    const fs::path pre = dir / "artifacts" / "preprocessing";
    for (const char* run : {"run1", "run3"}) fs::create_directories(pre / run);
    const std::string first = WriteFile(pre / "run1" / "3_standard_scaler.cyxstate.json", "{}");
    const std::string second = WriteFile(pre / "run3" / "3_standard_scaler.cyxstate.json", "{}");
    EndFittedStateRun(BeginFittedStateRun((pre / "run1").string(), {}), {first}, {});
    // Runs 2 and 2b restore node 3 from their kept results: both read run
    // 1's file. They started in the same millisecond: one run folder name.
    const uint64_t run2 = BeginFittedStateRun((pre / "run2").string(), {first});
    const uint64_t run2b = BeginFittedStateRun((pre / "run2").string(), {first});
    EndFittedStateRun(BeginFittedStateRun((pre / "run3").string(), {}), {second}, {});
    Check(fs::exists(first), "a file a run in progress uses is kept when another run replaces it");
    EndFittedStateRun(run2, {}, {});
    Check(fs::exists(first), "...while another run of the same folder name still uses it");
    EndFittedStateRun(run2b, {}, {});
    Check(!fs::exists(first) && fs::exists(second), "...and deleted when the last run using it ends");
    fs::remove_all(dir, ec);
}

// Every table of numbers in `table`, column by column (text columns left out).
std::map<std::string, std::vector<double>> NumberColumns(const std::shared_ptr<arrow::Table>& table) {
    std::map<std::string, std::vector<double>> out;
    for (const auto& field : table->schema()->fields())
        if (arrow::is_integer(field->type()->id()) || arrow::is_floating(field->type()->id()))
            out[field->name()] = Column(table, field->name());
    return out;
}

bool SameNumbers(const std::map<std::string, std::vector<double>>& a, const std::map<std::string, std::vector<double>>& b) {
    if (a.size() != b.size()) return false;
    for (const auto& [name, values] : a) {
        const auto other = b.find(name);
        if (other == b.end() || other->second.size() != values.size()) return false;
        for (size_t i = 0; i < values.size(); ++i)
            if (std::fabs(values[i] - other->second[i]) > 1e-6 * std::max(1.0, std::fabs(values[i]))) return false;
    }
    return true;
}

// One fitting node in a graph: it fits on the training rows; a copy in
// Transform Only applies its State to the training rows again (the same
// numbers as the fit: the values come from the State, nothing is refitted)
// and to the test rows (other numbers than a fit on the test rows would
// give: the training rows' values, not the test rows').
void CheckOperatorPair(const fs::path& dir, const std::string& type, const std::string& kind,
                       const std::map<std::string, std::string>& settings) {
    const std::string train_csv = (dir / "rows_train.csv").string();
    const std::string test_csv = (dir / "rows_test.csv").string();
    nlohmann::json graph;
    graph["nodes"] = nlohmann::json::array(
        {InputNode(1, "Training rows", train_csv), InputNode(2, "Test rows", test_csv),
         StepNode(3, type, kind, false, settings), StepNode(4, type, kind + " (training again)", true, settings),
         StepNode(5, type, kind + " (test)", true, settings), StepNode(6, type, kind + " fitted on the test rows", false, settings)});
    graph["links"] = nlohmann::json::array({LinkJson(1, 0, 3, 0), LinkJson(1, 0, 4, 0), LinkJson(3, 1, 4, 1),
                                            LinkJson(2, 0, 5, 0), LinkJson(3, 1, 5, 1), LinkJson(2, 0, 6, 0)});
    PipelineExecutor executor;
    executor.SetArtifactRoot((dir / "artifacts").string());
    Check(executor.ExecutePipeline(graph.dump()), kind + ": the run: " + executor.GetLastError());
    const auto fitted = NumberColumns(Result(executor, 3));
    Check(!fitted.empty(), kind + ": the fit gives number columns");
    Check(SameNumbers(NumberColumns(Result(executor, 4)), fitted),
          kind + ": the State applied to the training rows gives the fit's numbers");
    Check(!SameNumbers(NumberColumns(Result(executor, 5)), NumberColumns(Result(executor, 6))),
          kind + ": the test rows get the training rows' values, not their own");
    auto facts = executor.GetNodeRunFacts();
    Check(!facts[3].fitted_state.empty() && facts[4].fitted_state == facts[3].fitted_state &&
              facts[5].fitted_state == facts[3].fitted_state,
          kind + ": both copies applied the file the fitting node saved");
    // Another kind's State is refused.
    graph["nodes"][4]["type"] = type == "StandardScaler" ? "MinMaxScaler" : "StandardScaler";
    PipelineExecutor refused;
    refused.SetArtifactRoot((dir / "artifacts").string());
    Check(!refused.ExecutePipeline(graph.dump()) && refused.GetLastError().find("this State holds a ") != std::string::npos,
          kind + ": its State into another kind of node is refused: " + refused.GetLastError());
}

// The other ten nodes that fit (TOFIX253 1.4), the same way.
void CheckEveryFittingNode() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_fitted_state_nodes";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / "artifacts");
    WriteFile(dir / "rows_train.csv",
              "a,b,text\n1,5,cat dog\n2,3,dog fish\n3,8,cat bird\n6,1,fish fish\n4,6,dog cat\n");
    WriteFile(dir / "rows_test.csv", "a,b,text\n10,2,zebra cat\n0,9,dog\n4,4,bird bird\n");
    const std::map<std::string, std::string> numbers{{"columns", "a,b"}};
    CheckOperatorPair(dir, "MinMaxScaler", "MinMax Scaler", numbers);
    CheckOperatorPair(dir, "RobustScaler", "Robust Scaler", numbers);
    CheckOperatorPair(dir, "MaxAbsScaler", "Max-Abs Scaler", numbers);
    CheckOperatorPair(dir, "QuantileTransform", "Quantile Transform", {{"columns", "a,b"}, {"n_quantiles", "5"}});
    CheckOperatorPair(dir, "PowerTransform", "Power Transform", numbers);
    CheckOperatorPair(dir, "PCANode", "PCA", {{"feature_cols", "a,b"}, {"n_components", "2"}});
    CheckOperatorPair(dir, "TruncatedSVD", "Truncated SVD", {{"feature_cols", "a,b"}, {"n_components", "1"}});
    CheckOperatorPair(dir, "Whitening", "Whitening", {{"feature_cols", "a,b"}});
    CheckOperatorPair(dir, "CountVectorizer", "Count Vectorizer", {{"text_col", "text"}, {"stop_words", "none"}, {"norm", "none"}});
    CheckOperatorPair(dir, "TFIDFVectorizer", "TF-IDF", {{"text_col", "text"}, {"stop_words", "none"}});
    fs::remove_all(dir, ec);
}

// The decision boundary example's segments half: a Standard Scaler fits on
// the training rows, its Transform Only copy on the test rows takes its
// State, an SVM (RBF) on the scaled measures gets every one of the 62 test
// rows right (scikit-learn: 0 wrong; 15 on the raw measures).
void CheckExample() {
    const fs::path folder = fs::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "decision_boundary";
    std::ifstream in(folder / "decision_boundary.cyxgraph", std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    GraphDocument graph;
    std::string error;
    Check(ParseGraphDocument(text, graph, error), "the example loads: " + error);
    for (auto& node : graph.nodes) {
        const auto file = node.parameters.find("file_path");
        if (file != node.parameters.end()) file->second = (folder / file->second).generic_string();
    }
    Check(CheckFittedStateLinks(graph.nodes, graph.links).empty(), "the example's State link keeps the rules");
    const auto plan = plot::PlanNodeResult(10, graph.nodes, graph.links, [](const std::string&) { return false; });
    Check(plan.model && plan.test_id == 9 && plan.model_steps.size() == 1 && plan.model_steps[0].id == 11 &&
              plan.model_steps_adjacent && plan.model_raw_id == 6 && plan.test_raw_id == 8,
          "the segments plot: the scaler before the SVM, the rows before it");
    const fs::path artifacts = fs::temp_directory_path() / "cyxwiz_fitted_state_example";
    std::error_code ec;
    fs::remove_all(artifacts, ec);
    PipelineExecutor executor;
    executor.SetArtifactRoot(artifacts.string());
    Check(executor.ExecutePipeline(plan.pipeline_json), "the segments half runs: " + executor.GetLastError());
    const auto tested = Result(executor, 9);
    const auto truth = tested->GetColumnByName("segment");
    const auto said = tested->GetColumnByName("prediction");
    Check(truth && said && tested->num_rows() == 62, "62 test rows with their prediction");
    size_t wrong = 0;
    for (int64_t i = 0; i < tested->num_rows(); ++i)
        if ((*truth->GetScalar(i))->ToString() != (*said->GetScalar(i))->ToString()) ++wrong;
    Check(wrong == 0, "the SVM on the scaled measures: 0 of 62 wrong, got " + std::to_string(wrong));
    const auto facts = executor.GetNodeRunFacts();
    Check(facts.at(12).fitted_state == facts.at(11).fitted_state && !facts.at(11).fitted_state.empty(),
          "the test rows' scaler applied the training rows' values");
    fs::remove_all(artifacts, ec);
}

}  // namespace

int main() {
    CheckPins();
    CheckRules();
    CheckCompile();
    CheckSavedGraph();
    CheckView();
    CheckRun();
    CheckNamedFileKept();
    CheckFileInUseKept();
    CheckNamedSpellings();
    CheckEveryFittingNode();
    CheckExample();
    std::cout << "fitted state link: all checks passed\n";
    return 0;
}
