// The loss against the model's last operation (TOFIX242 2.7a, TRN-18): one
// case per cell of the loss / prediction-form table in loss_prediction_form.h.
// The behaviour reference is PyTorch 2.10 (run 2026-12-04 on logits z of one
// row, target 0):
//   CE(z) 0.2413, CE(softmax z) 0.7017 (double softmax trains another model);
//   CE(log_softmax z) = CE(z) 0.2413; NLL(log_softmax z) 0.2413 = CE(z);
//   NLL(z) -2.0, NLL(100 z) -200 (raw scores into NLL: no lower bound);
//   NLL(softmax z) -0.786 (probabilities into NLL: not NLL at all);
//   BCEWithLogits(sigmoid z) 0.5917 vs BCEWithLogits(z) 0.2201 (double sigmoid);
//   BCELoss on a raw score < 0: "all elements of input should be between 0 and 1";
//   softmax over one value is 1.0 (no gradient).

#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/model_builder.h"

#include <cyxwiz/tensor.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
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

// The compile issue code of the loss / last-op table.
const std::string kFormCode = "CW-C-0303";

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

gui::MLNode Node(int id, gui::NodeType type, const std::string& name, bool has_input = true) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    if (has_input) node.inputs.push_back(Pin(id * 10 + 1, gui::PinType::Tensor, "Input", true));
    node.outputs.push_back(Pin(id * 10 + 2, gui::PinType::Tensor, "Output", false));
    return node;
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int loss_id = 90;
    std::map<std::string, int> ids;

    void Link(int from_node, int from_pin, int to_node, int to_pin) {
        gui::NodeLink link;
        link.id = static_cast<int>(links.size()) + 1;
        link.from_node = from_node;
        link.from_pin = from_pin;
        link.to_node = to_node;
        link.to_pin = to_pin;
        links.push_back(link);
    }
};

// Data -> Dense(8) -> ReLU -> Dense(width) -> chain... -> loss; the data's
// labels -> the loss's targets; loss -> Adam. `chain` names the nodes after
// the last Dense, in order.
Graph MakeGraph(gui::NodeType loss_type, size_t width, const std::vector<gui::NodeType>& chain,
                const std::vector<gui::NodeType>& before_head = {}) {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Data";
    data.outputs = {Pin(11, gui::PinType::Tensor, "Data", false), Pin(12, gui::PinType::Labels, "Labels", false)};
    data.parameters["dataset_name"] = "loss_form_rows";
    data.parameters["shape"] = "[6]";
    g.nodes.push_back(data);

    int next = 2;
    int previous = 1, previous_pin = 11;
    const auto add = [&](gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
        gui::MLNode node = Node(next, type, name);
        node.parameters = std::move(params);
        g.nodes.push_back(node);
        g.Link(previous, previous_pin, node.id, node.inputs[0].id);
        previous = node.id;
        previous_pin = node.outputs[0].id;
        g.ids[name] = node.id;
        ++next;
    };
    add(gui::NodeType::Dense, "Hidden", {{"units", "8"}});
    add(gui::NodeType::ReLU, "Hidden ReLU");
    for (size_t i = 0; i < before_head.size(); ++i)
        add(before_head[i], "Before " + std::to_string(i), {{"units", "5"}});
    add(gui::NodeType::Dense, "Head", {{"units", std::to_string(width)}});
    for (size_t i = 0; i < chain.size(); ++i) add(chain[i], "Last " + std::to_string(i));

    gui::MLNode loss;
    loss.id = g.loss_id;
    loss.type = loss_type;
    loss.name = "Loss";
    loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(903, gui::PinType::Loss, "Loss", false)};
    g.nodes.push_back(loss);
    g.Link(previous, previous_pin, loss.id, 901);
    g.Link(1, 12, loss.id, 902);

    gui::MLNode adam;
    adam.id = 95;
    adam.type = gui::NodeType::Adam;
    adam.name = "Adam";
    adam.inputs = {Pin(951, gui::PinType::Loss, "Loss", true)};
    g.nodes.push_back(adam);
    g.Link(loss.id, 903, adam.id, 951);
    return g;
}

std::string IssuesText(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues) {
        const char* level = issue.level == cyxwiz::IssueLevel::Error     ? "Error"
                            : issue.level == cyxwiz::IssueLevel::Warning ? "Warning"
                                                                         : "Info";
        text += "\n    " + std::string(level) + " [" + issue.node_name + "] " + issue.message + " " +
                issue.error_code;
    }
    return text;
}

// The table's issue: none, or one at `level` on `node_id`, its text holding `words`.
enum class Expect { Nothing, Info, Warning, Error };

bool HasLayerFor(const cyxwiz::TrainingConfiguration& config, int node_id) {
    for (const auto& layer : config.layers)
        if (layer.node_id == node_id) return true;
    return false;
}

void CheckCell(const std::string& what, gui::NodeType loss_type, size_t width,
               const std::vector<gui::NodeType>& chain, Expect expect, bool on_last_op,
               const std::string& words, int left_out_last = -1) {
    Graph g = MakeGraph(loss_type, width, chain);
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    const int last_id = chain.empty() ? g.ids["Head"] : g.ids["Last " + std::to_string(chain.size() - 1)];
    // A left-out activation's Info is on it, not on the shape-only nodes after it.
    const int where = !on_last_op         ? g.loss_id
                      : left_out_last >= 0 ? g.ids["Last " + std::to_string(left_out_last)]
                                           : last_id;
    const cyxwiz::ValidationIssue* found = nullptr;
    int coded = 0;
    for (const auto& issue : config.issues) {
        if (issue.error_code != kFormCode) continue;
        ++coded;
        found = &issue;
    }
    if (expect == Expect::Nothing) {
        Check(coded == 0, what + ": no loss / last-op issue" + IssuesText(config));
    } else {
        const auto level = expect == Expect::Info      ? cyxwiz::IssueLevel::Info
                           : expect == Expect::Warning ? cyxwiz::IssueLevel::Warning
                                                       : cyxwiz::IssueLevel::Error;
        const bool right = coded == 1 && found && found->level == level && found->node_id == where &&
                           found->message.find(words) != std::string::npos;
        Check(right, what + ": one issue naming '" + words + "'" + IssuesText(config));
        if (expect == Expect::Error) Check(!config.is_valid, what + ": the graph is refused");
    }
    // Which chain node is left out of the trained model (left_out_last: its
    // index in `chain`; -1: every chain node is a layer). An Output node is
    // never a layer.
    for (size_t i = 0; i < chain.size(); ++i) {
        if (chain[i] == gui::NodeType::Output) continue;
        const int id = g.ids["Last " + std::to_string(i)];
        const bool left_out = static_cast<int>(i) == left_out_last;
        Check(HasLayerFor(config, id) != left_out,
              what + ": chain node " + std::to_string(i) + (left_out ? " is left out" : " is a layer"));
    }
    Check(config.output_activation_left_out_node_id ==
              (left_out_last >= 0 ? g.ids["Last " + std::to_string(left_out_last)] : -1),
          what + ": the left-out node is recorded on the configuration");
}

using T = gui::NodeType;

void CheckTable() {
    // A typed zero must mean the same as 0.0. The focal defaults apply
    // only when the graph does not supply the corresponding number.
    for (const std::string text : {"", "0", "0.0", " 0 "}) {
        Graph g = MakeGraph(T::FocalLoss, 3, {});
        for (auto& node : g.nodes) {
            if (node.id == g.loss_id && !text.empty())
                node.parameters = {{"alpha", text}, {"gamma", text}};
        }
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        Check(config.is_valid, "Focal graph compiles" + IssuesText(config));
        const auto settings = cyxwiz::ResolveLossConfiguration(config);
        Check(settings.alpha == (text.empty() ? 0.25f : 0.f) && settings.gamma == (text.empty() ? 2.f : 0.f),
              "Focal must preserve both numeric zeros in '" + text + "'");
    }
    {
        cyxwiz::TrainingConfiguration config;
        config.loss_type = T::SmoothL1Loss;
        config.loss_params["beta"] = "0";
        Check(cyxwiz::ResolveLossConfiguration(config).beta == 0.f, "SmoothL1 beta zero is L1");
        config.loss_type = T::HuberLoss;
        bool failed = false;
        try {
            (void)cyxwiz::ResolveLossConfiguration(config);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        Check(failed, "explicit invalid Huber beta must not silently select the default");
        config.loss_type = T::BCEWithLogits;
        config.loss_params = {{"pos_weight", "0"}};
        failed = false;
        try {
            (void)cyxwiz::ResolveLossConfiguration(config);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        Check(failed, "BCE pos_weight requires a positive value regardless of zero spelling");
    }
    // Cross Entropy, Focal and the Preference Loss: raw scores; Softmax left
    // out; Sigmoid warned.
    for (const T loss : {T::CrossEntropyLoss, T::FocalLoss, T::PreferencePairLoss}) {
        const std::string n = loss == T::CrossEntropyLoss ? "CE" : loss == T::FocalLoss ? "Focal" : "Preference";
        CheckCell(n + " after Dense", loss, 3, {}, Expect::Nothing, false, "");
        CheckCell(n + " after Tanh", loss, 3, {T::Tanh}, Expect::Nothing, false, "");
        CheckCell(n + " after ReLU", loss, 3, {T::ReLU}, Expect::Nothing, false, "");
        CheckCell(n + " after Sigmoid", loss, 3, {T::Sigmoid}, Expect::Warning, true, "Remove it");
        CheckCell(n + " after Hardsigmoid", loss, 3, {T::Hardsigmoid}, Expect::Warning, true, "Remove it");
        CheckCell(n + " after Softmax", loss, 3, {T::Softmax}, Expect::Info, true,
                  "left out of the trained model", 0);
        CheckCell(n + " after Softmax then Dropout and Output", loss, 3, {T::Softmax, T::Dropout, T::Output},
                  Expect::Info, true, "left out", 0);
        CheckCell(n + " after Softmax then Tensor Log", loss, 3, {T::Softmax, T::TensorLog}, Expect::Nothing,
                  false, "");
    }
    // The Info sits on the Softmax, not on the shape-only nodes after it.
    {
        Graph g = MakeGraph(T::CrossEntropyLoss, 3, {T::Softmax, T::Output});
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        bool on_softmax = false;
        for (const auto& issue : config.issues)
            on_softmax = on_softmax || (issue.error_code == kFormCode && issue.node_id == g.ids["Last 0"]);
        Check(on_softmax, "CE after Softmax then Output: the Info is on the Softmax" + IssuesText(config));
    }

    // BCE with Logits: raw scores; Sigmoid left out; log-probabilities refused.
    CheckCell("BCEWithLogits after Dense", T::BCEWithLogits, 1, {}, Expect::Nothing, false, "");
    CheckCell("BCEWithLogits after Tanh", T::BCEWithLogits, 1, {T::Tanh}, Expect::Nothing, false, "");
    CheckCell("BCEWithLogits after Sigmoid", T::BCEWithLogits, 1, {T::Sigmoid}, Expect::Info, true,
              "left out of the trained model", 0);
    CheckCell("BCEWithLogits after Hardsigmoid", T::BCEWithLogits, 1, {T::Hardsigmoid}, Expect::Info, true,
              "left out", 0);
    CheckCell("BCEWithLogits after Softmax", T::BCEWithLogits, 1, {T::Softmax}, Expect::Error, true,
              "always 1");
    CheckCell("BCEWithLogits after Softmax then Tensor Log", T::BCEWithLogits, 1, {T::Softmax, T::TensorLog},
              Expect::Error, false, "log-probabilities");

    // BCE Loss: probabilities only.
    CheckCell("BCE after Dense", T::BCELoss, 1, {}, Expect::Error, false, "put a Sigmoid right before");
    CheckCell("BCE after Tanh", T::BCELoss, 1, {T::Tanh}, Expect::Error, false, "put a Sigmoid right before");
    CheckCell("BCE after ReLU", T::BCELoss, 1, {T::ReLU}, Expect::Error, false, "BCE with Logits");
    CheckCell("BCE after Sigmoid", T::BCELoss, 1, {T::Sigmoid}, Expect::Nothing, false, "");
    CheckCell("BCE after Hardsigmoid", T::BCELoss, 1, {T::Hardsigmoid}, Expect::Nothing, false, "");
    CheckCell("BCE after Softmax", T::BCELoss, 1, {T::Softmax}, Expect::Error, true, "always 1");
    CheckCell("BCE after Softmax then Tensor Log", T::BCELoss, 1, {T::Softmax, T::TensorLog}, Expect::Error,
              false, "log-probabilities");

    // NLL Loss: log-probabilities only; it reads class indices (>= 2 outputs).
    CheckCell("NLL after Dense", T::NLLLoss, 3, {}, Expect::Error, false, "Softmax then Tensor Log");
    CheckCell("NLL after Sigmoid", T::NLLLoss, 3, {T::Sigmoid}, Expect::Error, false, "Cross Entropy");
    CheckCell("NLL after Softmax", T::NLLLoss, 3, {T::Softmax}, Expect::Error, false, "log-probabilities");
    CheckCell("NLL after Softmax then Tensor Log", T::NLLLoss, 3, {T::Softmax, T::TensorLog}, Expect::Nothing,
              false, "");

    // Continuous losses: any last op; only a Softmax over one value is refused.
    for (const T loss : {T::MSELoss, T::L1Loss, T::SmoothL1Loss, T::HuberLoss}) {
        const std::string n = "continuous loss " + std::to_string(static_cast<int>(loss));
        CheckCell(n + " after Dense", loss, 1, {}, Expect::Nothing, false, "");
        CheckCell(n + " after Sigmoid", loss, 1, {T::Sigmoid}, Expect::Nothing, false, "");
        CheckCell(n + " after Tanh", loss, 1, {T::Tanh}, Expect::Nothing, false, "");
        CheckCell(n + " after Softmax over 3", loss, 3, {T::Softmax}, Expect::Nothing, false, "");
        CheckCell(n + " after Softmax over 1", loss, 1, {T::Softmax}, Expect::Error, true, "always 1");
    }

    // Probability-mask losses: raw scores warned.
    for (const T loss : {T::SoftDiceLoss, T::TverskyLoss, T::JaccardLoss}) {
        const std::string n = "mask loss " + std::to_string(static_cast<int>(loss));
        CheckCell(n + " after Dense", loss, 1, {}, Expect::Warning, false, "put a Sigmoid");
        CheckCell(n + " after Sigmoid", loss, 1, {T::Sigmoid}, Expect::Nothing, false, "");
        CheckCell(n + " after Softmax over 3", loss, 3, {T::Softmax}, Expect::Nothing, false, "");
        CheckCell(n + " after Softmax then Tensor Log", loss, 3, {T::Softmax, T::TensorLog}, Expect::Warning,
                  false, "probability masks");
    }

    // Embedding losses: no form; a Softmax stays a layer. A Softmax over one
    // value is refused for them too: it is always 1, whatever the loss.
    CheckCell("Triplet after Dense", T::TripletLoss, 4, {}, Expect::Nothing, false, "");
    CheckCell("Triplet after Softmax", T::TripletLoss, 4, {T::Softmax}, Expect::Nothing, false, "");
    CheckCell("Contrastive after Sigmoid", T::ContrastiveLoss, 4, {T::Sigmoid}, Expect::Nothing, false, "");
    for (const T loss : {T::TripletLoss, T::ContrastiveLoss, T::CosineEmbeddingLoss}) {
        const std::string n = "embedding loss " + std::to_string(static_cast<int>(loss));
        CheckCell(n + " after Softmax over 1", loss, 1, {T::Softmax}, Expect::Error, true, "always 1");
    }

    // An op outside the table (a tensor op) gets no check.
    CheckCell("NLL after Tensor Exp", T::NLLLoss, 3, {T::TensorExp}, Expect::Nothing, false, "");
    CheckCell("BCE after Tensor Abs", T::BCELoss, 1, {T::TensorAbs}, Expect::Nothing, false, "");
}

// A Softmax inside the model (not the last op) is real maths: it stays.
void CheckMidPathSoftmaxStays() {
    Graph g = MakeGraph(T::CrossEntropyLoss, 3, {}, {T::Softmax, T::Dense});
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Check(HasLayerFor(config, g.ids["Before 0"]),
          "a Softmax before the last Dense stays in the trained model" + IssuesText(config));
    for (const auto& issue : config.issues)
        Check(issue.error_code != kFormCode, "a mid-path Softmax gets no loss / last-op issue" + IssuesText(config));
}

// Branches: Data -> Dense a, Dense b -> Add -> Dense(3) [-> Softmax] -> CE.
// The left-out Softmax hands its input on: the graph with it trains as the
// graph without it (the same forward pass and the same gradients).
Graph MakeBranchedGraph(bool with_softmax) {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = T::DataInput;
    data.name = "Data";
    data.outputs = {Pin(11, gui::PinType::Tensor, "Data", false), Pin(12, gui::PinType::Labels, "Labels", false)};
    data.parameters["dataset_name"] = "loss_form_branch_rows";
    data.parameters["shape"] = "[6]";
    g.nodes.push_back(data);
    auto a = Node(2, T::Dense, "Dense a");
    a.parameters["units"] = "4";
    auto b = Node(3, T::Dense, "Dense b");
    b.parameters["units"] = "4";
    gui::MLNode add;
    add.id = 4;
    add.type = T::Add;
    add.name = "Add";
    add.inputs = {Pin(41, gui::PinType::Tensor, "Input 1", true), Pin(43, gui::PinType::Tensor, "Input 2", true)};
    add.outputs = {Pin(42, gui::PinType::Tensor, "Output", false)};
    auto head = Node(5, T::Dense, "Head");
    head.parameters["units"] = "3";
    g.nodes.insert(g.nodes.end(), {a, b, add, head});
    g.Link(1, 11, 2, 21);
    g.Link(1, 11, 3, 31);
    g.Link(2, 22, 4, 41);
    g.Link(3, 32, 4, 43);
    g.Link(4, 42, 5, 51);
    int last = 5, last_pin = 52;
    if (with_softmax) {
        g.nodes.push_back(Node(6, T::Softmax, "Softmax"));
        g.Link(5, 52, 6, 61);
        last = 6;
        last_pin = 62;
    }
    gui::MLNode loss;
    loss.id = g.loss_id;
    loss.type = T::CrossEntropyLoss;
    loss.name = "Loss";
    loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
    loss.outputs = {Pin(903, gui::PinType::Loss, "Loss", false)};
    g.nodes.push_back(loss);
    g.Link(last, last_pin, loss.id, 901);
    g.Link(1, 12, loss.id, 902);
    gui::MLNode adam;
    adam.id = 95;
    adam.type = T::Adam;
    adam.name = "Adam";
    adam.inputs = {Pin(951, gui::PinType::Loss, "Loss", true)};
    g.nodes.push_back(adam);
    g.Link(loss.id, 903, adam.id, 951);
    return g;
}

bool SameValues(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
    if (a.Shape() != b.Shape()) return false;
    const float* x = a.ReadData<float>();
    const float* y = b.ReadData<float>();
    for (size_t i = 0; i < a.NumElements(); ++i)
        if (x[i] != y[i]) return false;
    return true;
}

void CheckBranchedSoftmaxTrainsLikeNone() {
    const Graph with = MakeBranchedGraph(true);
    const Graph without = MakeBranchedGraph(false);
    const auto config_with = cyxwiz::GraphCompiler{}.Compile(with.nodes, with.links, true);
    const auto config_without = cyxwiz::GraphCompiler{}.Compile(without.nodes, without.links, true);
    Check(!config_with.graph_op_node_ids.empty(), "the branched graph runs as a graph" + IssuesText(config_with));
    Check(config_with.output_activation_left_out_node_id == 6,
          "the branched graph's last Softmax is left out" + IssuesText(config_with));
    Check(config_with.layers.size() == config_without.layers.size(),
          "the branched graph with the left-out Softmax has the layers of the graph without it");
    auto built_with = cyxwiz::BuildExecutableFromConfig(config_with);
    auto built_without = cyxwiz::BuildExecutableFromConfig(config_without);
    Check(built_with.ok() && built_without.ok(),
          "both branched graphs build: " + built_with.error_message + built_without.error_message);
    if (!built_with.ok() || !built_without.ok()) return;
    built_without.model->SetParameters(built_with.model->GetParameters());
    built_with.model->SetTraining(true);
    built_without.model->SetTraining(true);

    std::vector<float> values(5 * 6), grads(5 * 3);
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(0.41f * static_cast<float>(i));
    for (size_t i = 0; i < grads.size(); ++i) grads[i] = std::cos(0.23f * static_cast<float>(i));
    const cyxwiz::Tensor input({5, 6}, values.data());
    const cyxwiz::Tensor grad({5, 3}, grads.data());
    Check(SameValues(built_with.model->Forward(input), built_without.model->Forward(input)),
          "the branched graph with the left-out Softmax gives the outputs of the graph without it");
    built_with.model->Backward(grad);
    built_without.model->Backward(grad);
    const auto gw = built_with.model->GetGradients();
    const auto gn = built_without.model->GetGradients();
    bool same = gw.size() == gn.size() && !gw.empty();
    for (const auto& [name, tensor] : gw) {
        const auto other = gn.find(name);
        same = same && other != gn.end() && SameValues(tensor, other->second);
    }
    Check(same, "the branched graph with the left-out Softmax gives the gradients of the graph without it");
}

// Images: the first Dense needs a Flatten before it on the path (TOFIX242
// 2.7b, TRN-18 part 3). A Flatten elsewhere in the graph (not on the path)
// does not flatten the images: it passed the check before.
void CheckImageFlattenOnPath() {
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> { return category == "image"; };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        return category == "image" ? cyxwiz::PreprocessingDomain::Image : cyxwiz::PreprocessingDomain::Tabular;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    for (const bool flatten_on_path : {false, true}) {
        Graph g;
        gui::MLNode data;
        data.id = 1;
        data.type = T::DataInput;
        data.name = "Images";
        data.outputs = {Pin(11, gui::PinType::Tensor, "Data", false), Pin(12, gui::PinType::Labels, "Labels", false)};
        data.parameters = {{"dataset_name", "loss_form_images"}, {"file_category", "image"}};
        auto resize = Node(2, T::Resize, "Resize");
        resize.parameters = {{"width", "8"}, {"height", "8"}};
        auto flatten = Node(3, T::Flatten, "Flatten");
        auto head = Node(4, T::Dense, "Head");
        head.parameters["units"] = "2";
        g.nodes = {data, resize, flatten, head};
        g.Link(1, 11, 2, 21);
        if (flatten_on_path) {
            g.Link(2, 22, 3, 31);
            g.Link(3, 32, 4, 41);
        } else {
            g.Link(2, 22, 4, 41);  // the Flatten stands beside the path, unlinked
        }
        gui::MLNode loss;
        loss.id = g.loss_id;
        loss.type = T::CrossEntropyLoss;
        loss.name = "Loss";
        loss.inputs = {Pin(901, gui::PinType::Tensor, "Predictions", true), Pin(902, gui::PinType::Labels, "Targets", true)};
        loss.outputs = {Pin(903, gui::PinType::Loss, "Loss", false)};
        gui::MLNode adam;
        adam.id = 95;
        adam.type = T::Adam;
        adam.name = "Adam";
        adam.inputs = {Pin(951, gui::PinType::Loss, "Loss", true)};
        g.nodes.push_back(loss);
        g.nodes.push_back(adam);
        g.Link(4, 42, g.loss_id, 901);
        g.Link(1, 12, g.loss_id, 902);
        g.Link(g.loss_id, 903, 95, 951);
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        bool refused = false;
        for (const auto& issue : config.issues)
            refused = refused || (issue.level == cyxwiz::IssueLevel::Error && issue.node_id == 4 &&
                                  issue.message.find("Flatten") != std::string::npos);
        Check(refused != flatten_on_path,
              std::string(flatten_on_path ? "a Flatten on the path: the image Dense compiles"
                                          : "an image graph with Dense first and a Flatten off the path is refused") +
                  IssuesText(config));
    }
    cyxwiz::SetGraphCompilerDatasetHooks({});
}

}  // namespace

int main() {
    CheckTable();
    CheckImageFlattenOnPath();
    CheckMidPathSoftmaxStays();
    CheckBranchedSoftmaxTrainsLikeNone();
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "test_graph_compiler_loss_form passed\n";
    return 0;
}
