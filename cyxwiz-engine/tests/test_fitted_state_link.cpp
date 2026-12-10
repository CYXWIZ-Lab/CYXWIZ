// Fitted state as a graph link (TOFIX253): a node that fits values in
// Fit + Transform hands them on its State output to a copy of it in
// Transform Only, as a classifier hands its Model to a predictor.
//
// Graph: the State pin moves with the Mode; the rules refuse rows on a State
// pin, State into a node of another kind, and State into a rows input, with
// the same words on the canvas and at Compile; a saved graph keeps the link.

#include "../src/core/fitted_state_link.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;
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
}  // namespace

int main() {
    CheckPins();
    CheckRules();
    CheckCompile();
    CheckSavedGraph();
    std::cout << "fitted state link: all checks passed\n";
    return 0;
}
