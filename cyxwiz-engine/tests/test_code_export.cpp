// The graph code export (core/code_export, TOFIX228 1.5a): GUI-free, the same
// text for the same graph, the PyTorch module each node becomes, and the
// refusals (empty graph, cycle, a layer the export cannot write).
#include "../src/core/data_parts.h"
#include "../src/core/code_export_checked.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/normalize_divisor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/sequence_length_readers.h"
#include "example_graph_test_util.h"
#include "noise_removal_graph_test_util.h"
#include "paired_speech_graph_test_util.h"

#include <cyxwiz/audio_training_draws.h>
#include "../src/core/graph_compiler_dataset_hooks.h"
#include <cyxwiz/optimizers/dense.h>
#include <cyxwiz/scheduler.h>
#include <cmath>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <random>
#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

bool Contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1;
    int next_pin = 1;
    int next_link = 1;

    int Add(gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (auto& [key, value] : params) node.parameters[key] = value;
        nodes.push_back(node);
        return node.id;
    }
    const gui::MLNode& Node(int id) const {
        for (const auto& node : nodes)
            if (node.id == id) return node;
        throw std::runtime_error("no node " + std::to_string(id));
    }
    // From output `out` of `from` to input `in` of `to`.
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

// Data -> Dense 16 -> ReLU -> Dropout -> Dense 3 -> CrossEntropy -> AdamW.
Graph Mlp() {
    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[8]"}});
    const int hidden = g.Add(gui::NodeType::Dense, "Hidden", {{"units", "16"}});
    const int relu = g.Add(gui::NodeType::ReLU, "ReLU");
    const int drop = g.Add(gui::NodeType::Dropout, "Dropout", {{"rate", "0.25"}});
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
    const int loss = g.Add(gui::NodeType::CrossEntropyLoss, "Loss");
    const int opt = g.Add(gui::NodeType::AdamW, "AdamW",
                          {{"learning_rate", "0.002"}, {"weight_decay", "0.05"}, {"grad_clip_norm", "1.5"}});
    g.Connect(data, hidden);
    g.Connect(hidden, relu);
    g.Connect(relu, drop);
    g.Connect(drop, head);
    g.Connect(head, loss);
    g.Connect(loss, opt);
    return g;
}

// An unweighted graph keeps Softmax in the model, with no loss to absorb it.
// The optional dump is consumed by the live Python parity check.
void CheckSequenceSoftmax(bool dump) {
    Graph graph;
    const int data = graph.Add(gui::NodeType::DataInput, "Sequence", {{"shape", "[3,4]"}});
    const int softmax = graph.Add(gui::NodeType::Softmax, "Probabilities");
    graph.Connect(data, softmax);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    using cyxwiz::CodeFramework;
    for (const auto& [target, name, expression] :
         std::vector<std::tuple<CodeFramework, std::string, std::string>>{
             {CodeFramework::PyTorch, "torch", "F.softmax(x, dim=-1)"},
             {CodeFramework::TensorFlow, "tf", "tf.nn.softmax(x, axis=-1)"},
             {CodeFramework::Keras, "keras", "layers.Softmax(axis=-1)"},
             {CodeFramework::PyCyxWiz, "cx", "cx.softmax(x, dim=-1)"}}) {
        const auto script = cyxwiz::ExportGraphCode(graph.nodes, graph.links, target, options).code;
        if (dump) std::cout << "BEGIN " << name << '\n' << script << "\nEND " << name << '\n' << std::flush;
        Check(Contains(script, expression), name + " normalizes the final feature dimension");
        Check(!Contains(script, "model.build(") && !Contains(script, "model.compile(") &&
                  !Contains(script, "# Training setup"),
              name + " avoids an invented input width and training loss for activation-only graphs");
        Check(!Contains(script, "def __init__(self):\n\n") &&
                  !Contains(script, "def __init__(self):\n    def"),
              name + " keeps an executable constructor for a functional model");
    }
    const auto mlp = Mlp();
    const auto cx = cyxwiz::ExportGraphCode(mlp.nodes, mlp.links, CodeFramework::PyCyxWiz, options).code;
    Check(Contains(cx, "def forward(self, x, training=False)") &&
              Contains(cx, "p=0.25, training=training)") && Contains(cx, "self.forward(x_train, training=True)"),
          "PyCyxWiz enables dropout only for training");
    Check(Contains(cx, "cx.Dense(in_features=8, out_features=16)") &&
              Contains(cx, "cx.Dense(in_features=16, out_features=3)") &&
              Contains(cx, "active.get_device_id()") && !Contains(cx, "cx.cuda_available()") &&
              !Contains(cx, "cx.set_device("),
          "PyCyxWiz uses graph widths and preserves the selected ArrayFire device");
}

void CheckPReLUProperties() {
    using cyxwiz::CodeFramework;
    auto graph = Mlp();
    auto& node = graph.nodes.at(2);
    node.type = gui::NodeType::PReLU;
    node.name = "Slopes";
    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    for (auto target : {CodeFramework::PyTorch, CodeFramework::TensorFlow,
                        CodeFramework::Keras, CodeFramework::PyCyxWiz}) {
        const auto emit = [&] { return cyxwiz::ExportGraphCode(graph.nodes, graph.links, target, plain).code; };
        node.parameters = {{"num_parameters", "001"}, {"init", "-0.1250"}};
        const auto code = emit();
        const bool keras = target == CodeFramework::TensorFlow || target == CodeFramework::Keras;
        Check(Contains(code, keras ? "Constant(-0.125), shared_axes=[1]" : "PReLU(num_parameters=1, init=-0.125)"),
              "PReLU canonical shared count and negative initial slope");
        node.parameters["num_parameters"] = "16";
        const auto per_feature = emit();
        Check(Contains(per_feature, keras ? "Constant(-0.125))" : "PReLU(num_parameters=16, init=-0.125)") &&
                  !Contains(per_feature, "shared_axes=[1]"), "PReLU per-feature slopes");
        for (auto count : {"0", "2x", "-1", "2147483648"}) {
            node.parameters["num_parameters"] = count;
            const auto invalid = emit();
            Check(Contains(invalid, "raise ValueError") && Contains(invalid, "PReLU num_parameters"),
                  "PReLU rejects malformed or out-of-range slope count");
        }
        node.parameters["num_parameters"] = "1";
        for (auto initial : {"1e-50", "nan", "0.25x"}) {
            node.parameters["init"] = initial;
            const auto invalid = emit();
            Check(Contains(invalid, "raise ValueError") && Contains(invalid, "PReLU init"),
                  "PReLU rejects invalid Float32 initial slope");
        }
    }
}

void CheckPyTorch() {
    const Graph g = Mlp();
    using Compiler = cyxwiz::GraphCompiler;
    const auto exported = Compiler{}.Compile(g.nodes, g.links, true, Compiler::Purpose::CodeExport);
    const auto imported = Compiler{}.Compile(g.nodes, g.links, true, Compiler::Purpose::ModelImport);
    Check(exported.backend_placements.empty() && exported.compiler_placement_fingerprint.empty() &&
              !imported.backend_placements.empty() && !imported.compiler_placement_fingerprint.empty(),
          "Only source export skips device placement and its fingerprint");
    Check(!exported.layers.empty() && exported.layers.size() == imported.layers.size() &&
              exported.output_activation_left_out_node_id == imported.output_activation_left_out_node_id &&
              exported.is_valid == imported.is_valid,
          "Source export keeps model layers, activation and validation");
    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    const auto first = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, plain);
    const auto second = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, plain);
    Check(!first.code.empty(), "PyTorch: the MLP exports");
    Check(first.code == second.code, "PyTorch: unstamped, the same graph gives the same text");
    Check(Contains(first.code, "# Generated at: (not stamped)"), "PyTorch: the unstamped header says so");
    Check(Contains(first.code, "class GeneratedModel(nn.Module):"), "PyTorch: GeneratedModel");
    Check(Contains(first.code, "F.dropout(x, p=0.25, training=self.training)"), "PyTorch: Dropout's rate");
    Check(Contains(first.code, "optim.AdamW(") && Contains(first.code, "lr=0.002") &&
              Contains(first.code, "weight_decay=0.05"),
          "PyTorch: the optimizer node's AdamW, lr and decay");
    Check(Contains(first.code, "clip_grad_norm_(model.parameters(), 1.5)"), "PyTorch: the clip norm");

    // Each parameter layer is one module, named in model order.
    Check(first.modules.size() == 2, "PyTorch: two modules (the two Dense), got " +
                                         std::to_string(first.modules.size()));
    if (first.modules.size() == 2) {
        Check(g.Node(first.modules[0].node_id).name == "Hidden" && first.modules[0].name == "layer0",
              "PyTorch: Hidden is self.layer0");
        Check(g.Node(first.modules[1].node_id).name == "Head" && first.modules[1].name == "layer1",
              "PyTorch: Head is self.layer1");
        Check(Contains(first.code, "self.layer0 = ") && Contains(first.code, "self.layer1 = "),
              "PyTorch: both modules are in __init__");
    }

    const auto stamped = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch);
    Check(!Contains(stamped.code, "(not stamped)") && Contains(stamped.code, "# Generated at: 20"),
          "PyTorch: by default the header has the local time");
}

void CheckOtherFrameworks() {
    const Graph g = Mlp();
    for (const auto& [framework, name, marker] :
         std::vector<std::tuple<cyxwiz::CodeFramework, std::string, std::string>>{
             {cyxwiz::CodeFramework::TensorFlow, "TensorFlow", "tensorflow"},
             {cyxwiz::CodeFramework::Keras, "Keras", "keras"},
             {cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz", "pycyxwiz"}}) {
        const auto out = cyxwiz::ExportGraphCode(g.nodes, g.links, framework);
        Check(Contains(out.code, marker), name + ": exports (names " + marker + ")");
        Check(out.modules.empty(), name + ": no PyTorch module list");
    }
}

// A small tabular classifier with the canvas's separate target link.
Graph CsvClassifier(bool regression, bool sgd, gui::NodeType objective) {
    using gui::NodeType;
    Graph g;
    const int data = g.Add(NodeType::DataInput, "Features", {{"source_type", "file"}, {"file_category", "tabular"},
                           {"file_type", "csv"}, {"has_header", "true"}, {"label_column", "class"},
                           {"shape", "[2]"}});
    const int split = g.Add(NodeType::DataSplit, "Split", {{"train_ratio", "0.6"}, {"val_ratio", "0.2"},
                            {"test_ratio", "0.2"}, {"seed", "37"}, {"stratified", "true"}});
    const int loader = g.Add(NodeType::DataLoader, "Loader", {{"batch_size", "3"}, {"epochs", "2"},
                             {"shuffle", "true"}, {"seed", "11"}});
    const int norm = regression ? g.Add(NodeType::Normalize, "Normalize", {{"statistics", "training"}, {"per", "column"}}) : 0;
    const int dense = g.Add(NodeType::Dense, "Hidden", {{"units", "4"}});
    const int relu = g.Add(regression ? NodeType::Tanh : NodeType::ReLU, "Activation");
    const int drop = g.Add(NodeType::Dropout, "Dropout", {{"rate", "0.25"}});
    const int head = g.Add(NodeType::Dense, "Head", {{"units", regression ? "1" : "2"}});
    const int loss = g.Add(regression ? objective : NodeType::CrossEntropyLoss, "Loss");
    if (regression) {
        g.nodes.front().parameters["file_path"] = "regression.csv";
        g.nodes.front().parameters["column_roles"] =
            R"({"id":"id","batch":"ignore","w":"weight","notes":"ignore","class":"ignore","feature":"numeric"})";
        if (objective == NodeType::SmoothL1Loss || objective == NodeType::HuberLoss)
            g.nodes.back().parameters["beta"] = "0.375";
    }
    const int opt = sgd ? g.Add(NodeType::SGD, "SGD", {{"learning_rate", "0.025"}, {"momentum", "0.65"},
                                                      {"nesterov", "true"}})
                        : g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    g.Connect(data, split);
    g.Connect(split, loader);
    if (regression) g.Connect(loader, norm);
    g.Connect(regression ? norm : loader, dense);
    g.Connect(dense, relu);
    g.Connect(relu, drop);
    g.Connect(drop, head);
    g.Connect(head, loss);
    g.Connect(loader, loss, 1, 1);
    g.Connect(loss, opt);
    return g;
}

// An asymmetric 2-input, 2-class dense classifier. The optimizer is linked
// only to Loss and must never become a model layer or a default Adam update.
void CheckOptimizerExports(bool dump) {
    using cyxwiz::CodeFramework;
    using gui::NodeType;
    struct Case {
        NodeType type;
        const char* name;
        const char* option;
        const char* value;
        const char* torch_option;
    };
    const std::vector<Case> cases = {
        {NodeType::Adadelta, "Adadelta", "rho", "0.75", "rho"},
        {NodeType::LAMB, "LAMB", "weight_decay", "0.125", nullptr},
        {NodeType::Lion, "Lion", "beta2", "0.875", nullptr},
        {NodeType::Adamax, "Adamax", "beta1", "0.625", "betas"},
        {NodeType::RAdam, "RAdam", "epsilon", "0.0005", "eps"},
        {NodeType::Adafactor, "Adafactor", "decay_rate", "0.75", "beta2_decay"},
        {NodeType::Muon, "Muon", "ns_steps", "3", nullptr},
        {NodeType::ASGD, "ASGD", "power", "0.5", "alpha"},
        {NodeType::Rprop, "Rprop", "eta_minus", "0.25", "etas"},
        {NodeType::LARS, "LARS", "trust_coefficient", "0.125", nullptr},
    };
    const std::vector<std::pair<CodeFramework, std::string>> targets = {
        {CodeFramework::PyTorch, "torch"}, {CodeFramework::TensorFlow, "tf"},
        {CodeFramework::Keras, "keras"}, {CodeFramework::PyCyxWiz, "cx"}};
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    for (const auto& test : cases) {
        // The loss and state pins are common to optimizer nodes.
        const auto select = [&](Graph& graph) {
            auto& node = graph.nodes.back();
            node.type = test.type;
            node.name = test.name;
            node.parameters = {{"lr", "0.015625"}, {test.option, test.value}};
        };
        Graph graph = CsvClassifier(false, false, NodeType::MSELoss);
        select(graph);
        std::string error;
        for (const auto& [target, label] : targets) {
            const auto text = cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, target, error, options);
            const std::string tag = label + "_" + test.name;
            if (target != CodeFramework::PyCyxWiz && test.type != NodeType::Adadelta &&
                !(target == CodeFramework::PyTorch && test.torch_option)) {
                Check(text.empty() && Contains(error, test.name), tag + " explicit refusal: " + error);
                continue;
            }
            const auto start = text.find("CONFIG = ");
            const auto finish = text.find("\n}\n", start);
            Check(error.empty() && start != std::string::npos && finish != std::string::npos &&
                      Contains(text, "def train_csv("), tag + " runnable CSV export: " + error);
            if (start == std::string::npos || finish == std::string::npos) continue;
            const auto config = nlohmann::json::parse(text.substr(start + 9, finish + 2 - (start + 9)));
            const auto& settings = config.at("optimizer_options");
            const bool torch = target == CodeFramework::PyTorch;
            const auto& value = settings.at(torch ? test.torch_option : test.option);
            const double expected = std::stof(test.value) * (torch && test.type == NodeType::Adafactor ? -1 : 1);
            Check(config.at("optimizer") == test.name && config.at("lr") == 0.015625 &&
                      (value.is_array() ? value.at(0) : value) == expected,
                  tag + " uses the canvas's legacy lr and explicit setting");
            if (dump) std::cout << "BEGIN " << tag << '\n' << text << "\nEND " << tag << '\n' << std::flush;
        }
        auto plain = Mlp();
        select(plain);
        const auto source = cyxwiz::ExportGraphCodeChecked(plain.nodes, plain.links, CodeFramework::PyTorch, error, options);
        Check(test.torch_option ? Contains(source, std::string("optimizer = optim.") + test.name + "(")
                                : source.empty() && Contains(error, test.name),
              std::string(test.name) + " standalone PyTorch support or explicit refusal: " + error);
        Check(cyxwiz::ExportGraphCodeChecked(plain.nodes, plain.links, CodeFramework::PyCyxWiz, error, options).empty() &&
                  Contains(error, test.name), std::string(test.name) + " no placeholder SDK trainer");
        graph.nodes.back().parameters[test.option] = "0.9bad";
        Check(cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, CodeFramework::PyCyxWiz, error, options).empty() &&
                  Contains(error, test.option), std::string(test.name) + " invalid property blocks export: " + error);
    }
    auto plain = Mlp();
    plain.nodes.back().type = NodeType::Rprop;
    plain.nodes.back().parameters = {{"lr_schedule", "warmup_cosine"}};
    std::string error;
    Check(cyxwiz::ExportGraphCodeChecked(plain.nodes, plain.links, CodeFramework::PyTorch, error, options).empty() &&
              Contains(error, "Rprop"), "decline incompatible Rprop rate scaling");
    plain.nodes.back().type = NodeType::Adafactor;
    plain.nodes.back().parameters = {{"clip_threshold", "0.5"}};
    Check(cyxwiz::ExportGraphCodeChecked(plain.nodes, plain.links, CodeFramework::PyTorch, error, options).empty() &&
              Contains(error, "clip_threshold"), "decline unsupported Adafactor clipping threshold");
    plain.nodes.back().type = NodeType::Adadelta;
    plain.nodes.back().parameters.clear();
    const auto source = cyxwiz::ExportGraphCodeChecked(plain.nodes, plain.links, CodeFramework::PyTorch, error, options);
    Check(Contains(source, "optim.Adadelta(model.parameters(), lr=1.0,") && Contains(source, "\"eps\""),
          "Adadelta without serialized properties keeps the canvas rate and epsilon");
    const int loss = plain.nodes.at(plain.nodes.size() - 2).id;
    const int second = plain.Add(NodeType::Lion, "Second optimizer");
    plain.Connect(loss, second);
    Check(cyxwiz::ExportGraphCodeChecked(plain.nodes, plain.links, CodeFramework::PyTorch, error, options).empty() &&
              Contains(error, "second optimizer"), "a second optimizer must not disappear during export");
}

void CheckOptimizerSchedules(bool dump) {
    using cyxwiz::CodeFramework;
    using gui::NodeType;
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    std::string error;
    const auto export_torch = [&](const Graph& graph) {
        return cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, CodeFramework::PyTorch, error, options);
    };

    // With lambda=0, unit gradients and StepLR(1, 0.1), CyxWiz goes
    // 1 -> 0.9 -> 0.89. Stock ASGD uses the previous eta and reaches 0.8.
    auto graph = Mlp();
    auto& optimizer = graph.nodes.back();
    optimizer.type = NodeType::ASGD;
    optimizer.name = "ASGD";
    optimizer.parameters = {{"learning_rate", "0.1"}, {"lambd", "0"}, {"lr_schedule", "warmup_linear"}};
    Check(export_torch(graph).empty() && Contains(error, "scheduled ASGD"),
          "decline ASGD with an update schedule");
    optimizer.parameters.erase("lr_schedule");
    const int id = optimizer.id;
    const int step = graph.Add(NodeType::StepLR, "StepLR", {{"step_size", "1"}, {"gamma", "0.1"}});
    graph.Connect(id, step);
    Check(export_torch(graph).empty() && Contains(error, "scheduled ASGD"),
          "decline ASGD with an epoch scheduler");

    // Run the emitted setup with 20, 4 and 4 total updates respectively.
    const auto schedule = [&](const char* tag, const char* kind, const char* ratio) {
        auto model = Mlp();
        auto& node = model.nodes.back();
        node.type = NodeType::Adamax;
        node.name = "Adamax";
        node.parameters = {{"learning_rate", "0.125"}, {"lr_schedule", kind},
                           {"warmup_ratio", ratio}, {"min_lr_ratio", "0.5"}};
        const auto source = export_torch(model);
        Check(error.empty() && Contains(source, "optim.Adamax("), std::string(tag) + " setup: " + error);
        if (dump) {
            std::cout << "BEGIN " << tag << '\n' << source << "\nEND " << tag << '\n';
            // Include the rate before each update and after the last step.
            // The companion Python test executes the emitted scheduler.
            cyxwiz::DenseOptimizer native(cyxwiz::OptimizerType::Adamax, 0.125);
            std::vector<double> rates;
            auto record = [&](cyxwiz::LRScheduler& schedule, int count) {
                rates.push_back(native.GetLearningRate());
                for (int i = 1; i <= count; ++i) {
                    schedule.Step(i);
                    rates.push_back(native.GetLearningRate());
                }
            };
            const float share = std::stof(ratio);
            if (std::string(kind) == "one_cycle") {
                cyxwiz::OneCycleLR cycle(&native, 0.125, 4, share);
                record(cycle, 4);
            } else {
                cyxwiz::WarmupDecayLR linear(&native, 0.125, static_cast<int>(std::llround(20.0 * share)),
                                              20, "linear", 0.5);
                record(linear, 20);
            }
            std::cout << "RATES " << tag << " " << nlohmann::json(rates).dump() << '\n' << std::flush;
        }
        return source;
    };
    const auto warmup = schedule("warmup_half", "warmup_linear", "0.125");
    Check(Contains(warmup, "warmup_ratio = 0.125") && Contains(warmup, "fraction >= 0.5") &&
              !Contains(warmup, "warmup = round("), "warmup rounds 2.5 updates up to three");
    Check(Contains(schedule("cycle_zero", "one_cycle", "0"), "warmup_ratio = 0.0"),
          "zero is a float for PyTorch OneCycleLR");
    const auto peak = schedule("cycle_peak", "one_cycle", "0.25");
    Check(Contains(peak, "warmup_ratio * total_updates == 1.0") &&
              Contains(peak, "CosineAnnealingLR(optimizer, T_max=total_updates - 1") &&
              Contains(peak, "pct_start=warmup_ratio"), "one rising update starts at the peak without dividing by zero");
    if (!dump) {
        const auto precise = schedule("cycle_float32", "one_cycle", "0.001");
        Check(Contains(precise, "warmup_ratio = " + nlohmann::json(0.001f).dump()),
              "use the compiler's Float32 ratio before determining cycle boundaries");
    }
}

void CheckCsvClassifier(bool dump, bool regression = false, bool sgd = false,
                        gui::NodeType objective = gui::NodeType::MSELoss) {
    using cyxwiz::CodeFramework;
    auto g = CsvClassifier(regression, sgd, objective);
    cyxwiz::CodeExportOptions opts;
    opts.timestamp = false;
    // This fixture has no terminal activation. Prevent diagnostic output
    // from another model-import compile interleaving with the Python dump.
    if (dump) opts.output_activation_left_out_node_id = -1;
    for (const auto& [framework, name] : std::vector<std::pair<CodeFramework, std::string>>{
             {CodeFramework::PyTorch, "torch"}, {CodeFramework::TensorFlow, "tf"},
             {CodeFramework::Keras, "keras"}, {CodeFramework::PyCyxWiz, "cx"}}) {
        std::string error;
        const auto source = cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, framework, error, opts);
        Check(error.empty() && !source.empty(), name + " CSV: " + error);
        Check(Contains(source, "getattr(sys, \"cyxwiz_engine\", False)") &&
                  Contains(source, "trained_model = train_csv(CONFIG[\"path\"])"),
              name + " uses the graph's path in the embedded script editor");
        Check(Contains(source, "def load_inference(path):") && Contains(source, "allow_pickle=False") &&
                  Contains(source, "--save-inference"), name + " saves and restores CSV inference");
        if (sgd) {
            Check(Contains(source, "\"optimizer\": \"sgd\"") && Contains(source, "\"nesterov\": \"true\"") &&
                      Contains(source, "\"momentum\": \"0.65\""), name + " keeps SGD settings");
        }
        Check(Contains(source, "def train_csv(path, *, save_to=None):") && Contains(source, "def predict(model, x):") &&
                  !Contains(source, "in_features=AUTO") && !Contains(source, "None, 784") &&
                  !Contains(source, "TODO: Add your training data"),
              name + " emits runnable CSV training");
        Check(Contains(source, "import csv\n") && !Contains(source, "import math\n") &&
                  Contains(source, "import numpy as np\n") &&
                  source.find("import numpy as np") == source.rfind("import numpy as np"),
              name + " imports each CSV dependency once");
        if (framework == CodeFramework::PyCyxWiz)
            Check(Contains(source, "device.activate_exact(True)") && Contains(source, "cx.initialize()") &&
                      Contains(source, "active.get_device_id()") && Contains(source, "result.effective_device_id == index") &&
                      Contains(source, "_prepare_device()\n    model = cx.Sequential()"),
                  "PyCyxWiz activates a device before allocating weights");
        if (framework == CodeFramework::TensorFlow)
            Check(Contains(source, "self.layer1 = layers.Dropout(0.25)") &&
                      Contains(source, "self.layer1(x, training=training)") && Contains(source, "x = self.layer2(x)"),
                  "TensorFlow reuses Dropout and still calls the output layer");
        if (framework == CodeFramework::PyTorch)
            Check(!Contains(source, "class PositionalEncoding") && !Contains(source, "class ConfigurableAttention"),
                  "Dense CSV exports do not emit transformer helpers");
        if (regression) {
            Check(Contains(source, "\"scale\": \"column\"") && Contains(source, "\"task\": \"regression\"") &&
                      Contains(source, "fit_normalize(x, parts)") && Contains(source, "FittedModel(model, stats, columns)"),
                  name + " scales raw regression inputs with saved training statistics");
            Check(Contains(source, "\"excluded\"") && Contains(source, "\"weight\"") && Contains(source, "\"ignore\""),
                  name + " carries column exclusions into the CSV reader");
        }
        if (dump) std::cout << "BEGIN " << name << '\n' << source << "\nEND " << name << '\n' << std::flush;
    }
    if (!dump) {
        if (sgd) {
            g.nodes.back().parameters["momentum"] = "0";
            std::string reason;
            Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::Keras, reason, opts).empty() &&
                      Contains(reason, "Nesterov"), "refuse Nesterov with no momentum");
            return;
        }
        if (regression) {
            std::string reason;
            if (objective == gui::NodeType::SmoothL1Loss || objective == gui::NodeType::HuberLoss) {
                auto& loss = g.nodes[g.nodes.size() - 2];
                loss.parameters["beta"] = "0";
                const bool ok = !cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, reason, opts).empty();
                Check(ok == (objective == gui::NodeType::SmoothL1Loss), "zero beta allowed only for Smooth L1");
                loss.parameters["beta"] = "1.0bad";
                Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::Keras, reason, opts).empty() &&
                          Contains(reason, "beta"), "malformed beta blocks export");
                return;
            }
            g.nodes.front().parameters["column_roles"] = "[]";
            Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, reason, opts).empty() &&
                      Contains(reason, "column_roles"), "invalid column roles cannot silently include excluded features");
            g.nodes.front().parameters["column_roles"] = R"({"batch":"group"})";
            Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, reason, opts).empty() &&
                      Contains(reason, "keeps the rows of one 'batch' together, which the exported script does not do"),
                  "a split by groups is refused, not written as one by rows: " + reason);
            g.nodes.front().parameters.erase("column_roles");
            auto& params = g.nodes[3].parameters;
            params["statistics"] = "same";
            params["std"] = "2.5e-1";
            params["mean"] = "-1.5";
            Check(!cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, reason, opts).empty(),
                  "finite signed and scientific notation accepted");
            for (const char* invalid : {"0", "-1", "inf", "nan", "1e50", "1e-60", "1e", "1x", " 2", "+2", "2 "}) {
                params["std"] = invalid;
                Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, reason, opts).empty() &&
                          Contains(reason, "Normalize"), std::string("invalid typed standard deviation blocks export: ") + invalid);
            }
            params["statistics"] = "training";
            params["per"] = "channel";
            Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyCyxWiz, reason, opts).empty() &&
                      Contains(reason, "Normalize"), "image statistics on a numeric table block export");
            return;
        }
        std::string error;
        auto& adam = g.nodes.back().parameters;
        adam["weight_decay"] = "-0.00e+12";
        Check(!cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, error, opts).empty(),
              "an exact zero with exponent keeps CSV training available");
        for (const char* invalid : {"1e-999", "0x0", "0.1", "0.e", "0,0"}) {
            adam["weight_decay"] = invalid;
            Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, error, opts).empty() &&
                      Contains(error, "optimizer update"), std::string("invalid or nonzero weight decay blocks CSV training: ") + invalid);
        }
        adam.erase("weight_decay");
        g.nodes[2].parameters["grad_accum_steps"] = "3";
        Check(cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, error, opts).empty() &&
                  Contains(error, "optimizer update"), "unsupported accumulation cannot silently change the recipe");
        return;
    }
    // Feed the live comparison actual Engine partitions and Arrow batch order.
    std::vector<uint32_t> classes;
    if (regression) {
        std::vector<double> y;
        for (int i = 0; i < 31; ++i) y.push_back((i % 9 - 4) * 0.25);
        const auto bins = cyxwiz::QuantileBins::FromSample(y, y.size());
        for (const auto value : y) classes.push_back(bins.BinOf(value));
        cyxwiz::TableNormalize normalize;
        normalize.Set(0, 1, true, {2, 7}, {2, 1}, 2);
        float rows[]{0, 7, 4, 7, 12, 8};
        normalize.Apply(rows, 6, 2);
        std::cout << "SCALED";
        for (const auto value : rows) std::cout << ' ' << value;
        std::cout << '\n';
    } else {
        for (uint32_t i = 0; i < 13; ++i) classes.push_back(i % 2);
    }
    const auto parts = cyxwiz::AssignSplitPartitions(classes.size(), classes, 0.6f, 0.2f, 0.2f, true, 37);
    std::cout << "PARTITIONS";
    for (auto p : parts) std::cout << ' ' << static_cast<int>(p);
    std::cout << '\n';
    for (int epoch = 1; epoch <= 2; ++epoch) {
        std::vector<size_t> indices;
        for (size_t i = 0; i < parts.size(); ++i) if (parts[i] == 0) indices.push_back(i);
        std::mt19937 rng(static_cast<uint32_t>(cyxwiz::TrainingEpochSeed(11, epoch)));
        cyxwiz::portable::Shuffle(indices.begin(), indices.end(), rng);
        std::cout << "EPOCH" << epoch;
        for (auto i : indices) std::cout << ' ' << i;
        std::cout << '\n';
    }
}

void CheckRefusals() {
    Check(cyxwiz::ExportGraphCode({}, {}, cyxwiz::CodeFramework::PyTorch).code.empty(), "an empty graph exports nothing");

    Graph cycle;
    const int a = cycle.Add(gui::NodeType::Dense, "A", {{"units", "4"}});
    const int b = cycle.Add(gui::NodeType::Dense, "B", {{"units", "4"}});
    cycle.Connect(a, b);
    cycle.Connect(b, a);
    Check(cyxwiz::ExportGraphCode(cycle.nodes, cycle.links, cyxwiz::CodeFramework::PyTorch).code.empty(),
          "a graph with a cycle exports nothing");

    Graph blocked = Mlp();
    const int conv3d = blocked.Add(gui::NodeType::Conv3D, "Volume");
    blocked.Connect(blocked.nodes.front().id, conv3d);
    const auto out = cyxwiz::ExportGraphCode(blocked.nodes, blocked.links, cyxwiz::CodeFramework::PyTorch);
    Check(Contains(out.code, "raise ValueError(") && Contains(out.code, "Volume") && Contains(out.code, "Conv3D"),
          "a layer the export cannot write: a script that raises with the node and the reason");
    using cyxwiz::CodeFramework;
    std::string error;
    auto checked = [&](const Graph& graph, CodeFramework target) {
        return cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, target, error);
    };
    Check(checked(blocked, CodeFramework::PyTorch).empty() && Contains(error, "Volume") && Contains(error, "Conv3D"),
          "Editor reports the refused node instead of loading a throwing script");
    Check(checked(cycle, CodeFramework::PyTorch).empty() && Contains(error, "cycles"), "Editor reports cycles");
    Check(checked({}, CodeFramework::PyTorch).empty() && !error.empty(), "Editor reports an empty graph");
    Check(!checked(Mlp(), CodeFramework::PyTorch).empty() && error.empty(), "Success clears a previous error");
    for (const auto target : {CodeFramework::TensorFlow, CodeFramework::Keras, CodeFramework::PyCyxWiz}) {
        auto unsupported = Mlp();
        unsupported.nodes[2].type = target == CodeFramework::PyCyxWiz ? gui::NodeType::BatchNorm
                                                                      : gui::NodeType::TransformerEncoder;
        Check(checked(unsupported, target).empty() && !error.empty(), "Editor reports unsupported framework layers");
    }
}

// The Data Loader's settings that choose the rows of a batch, and class
// balancing: a training script refuses the first and names the rest.
void CheckLoaderSettingsExport() {
    using cyxwiz::CodeFramework;
    cyxwiz::CodeExportOptions opts;
    opts.timestamp = false;
    const auto script = [&](const std::map<std::string, std::string>& settings, std::string& error) {
        auto g = CsvClassifier(false, false, gui::NodeType::MSELoss);
        for (auto& node : g.nodes)
            if (node.type == gui::NodeType::DataLoader)
                for (const auto& [key, value] : settings) node.parameters[key] = value;
        return cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyTorch, error, opts);
    };
    const std::string about = "# Settings of the graph's Data Loader that this code does not apply: ";
    std::string error;
    const std::string plain = script({}, error);
    Check(!plain.empty() && error.empty() && !Contains(plain, about), "a plain Data Loader exports as before: " + error);
    Check(script({{"rows_to_use", "all"}, {"views_per_row", "1"}, {"stop_after_steps", "0"}}, error) == plain,
          "settings at rest leave the code the same, character for character");
    for (const auto& [key, value, name] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"rows_to_use", "one_batch", "Rows to use"},
             {"weight_column", "w", "Weight column"},
             {"rows_per_class", "1", "Rows per class"},
             {"views_per_row", "2", "Views of a row"},
             {"batches_per_epoch", "5", "Batches an epoch"}})
        Check(script({{key, value}}, error).empty() && Contains(error, name),
              "a script that would train on other rows is refused by the setting's name: " + error);
    const std::string limited = script({{"stop_after_steps", "50"}, {"balance_classes", "true"}}, error);
    Check(limited == about + "balance_classes = \"true\", stop_after_steps = \"50\"\n" + plain,
          "what the code does not apply is its first line, and the rest is the same: " + limited.substr(0, 160) + error);
}

// Data [6, 3] -> recurrent -> Dense 1 -> `loss` -> Adam.
Graph Recurrent(gui::NodeType recurrent, const std::string& return_sequences, gui::NodeType loss,
                std::map<std::string, std::string> loss_params = {}) {
    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[6,3]"}});
    const int rnn = g.Add(recurrent, "Recurrent",
                          {{"input_size", "3"}, {"hidden_size", "5"}, {"return_sequences", return_sequences}});
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "1"}});
    const int loss_node = g.Add(loss, "Loss", std::move(loss_params));
    const int opt = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(data, rnn);
    g.Connect(rnn, head);
    g.Connect(head, loss_node);
    g.Connect(loss_node, opt);
    return g;
}

std::string PyTorchOf(const Graph& g) {
    return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch).code;
}

// The Engine hands the next layer the last time step unless the recurrent
// layer returns sequences; the criterion is the graph's loss node.
void CheckAudioAndTokenExport(bool dump) {
    using T = gui::NodeType;
    const auto generate = [](const Graph& g) {
        return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyCyxWiz).code;
    };
    auto emit = [&](const std::string& tag, const std::string& code) {
        if (dump) std::cout << "BEGIN " << tag << "\n" << code << "\nEND " << tag << "\n" << std::flush;
    };
    Graph tags;
    int prev = tags.Add(T::DataInput, "Input", {{"shape", "[5,3]"}});
    auto append = [&](Graph& graph, T kind, std::map<std::string, std::string> params = {}) {
        int id = graph.Add(kind, "Stage", std::move(params));
        graph.Connect(prev, id);
        prev = id;
    };
    append(tags, T::GRU, {{"hidden_size", "4"}, {"return_sequences", "true"}, {"bidirectional", "true"}});
    append(tags, T::TimeDistributed, {{"units", "4"}});
    append(tags, T::CrossEntropyLoss, {{"ignore_index", "-7"}});
    append(tags, T::Adam);
    const auto training = generate(tags);
    Check(Contains(training, "\"ignore_index\": -7") && Contains(training, "cx.mask_token_targets("),
          "Time Distributed CE masks padding with the configured ignore index");
    emit("tags", training);
    tags.nodes[1].parameters["return_sequences"] = "false";
    Check(Contains(generate(tags), "Enable return_sequences"), "reject a scalar readout for tagging");
    tags.nodes[1].parameters["return_sequences"] = "true";
    tags.nodes[2].parameters["tie_embedding"] = "true";
    Check(Contains(generate(tags), "requires an embedding"), "reject a tied head without an embedding");

    for (const auto feature : {T::DataInput, T::Spectrogram, T::MelSpectrogram, T::MFCC}) {
        Graph g;
        const bool raw = feature == T::DataInput;
        prev = g.Add(T::DataInput, "Recordings", {{"file_category", "audio"}, {"sample_rate", "8000"},
                     {"audio_clip_mode", raw ? "head" : "whole"}, {"max_duration", "0.008"}});
        if (!raw)
            append(g, feature, {{"n_fft", "32"}, {"hop_length", "8"}, {"n_mels", "6"}, {"n_mfcc", "4"},
                                {"scale", "db"}, {"top_db", "45"}});
        append(g, T::GRU, {{"hidden_size", "4"}, {"return_sequences", "true"}});
        append(g, T::AttentivePool, {{"attention_size", "5"}});
        append(g, T::Dense, {{"units", "6"}});
        append(g, T::CosineDense, {{"classes", "typed"}, {"num_classes", "3"}, {"scale", "7"}});
        append(g, T::AngularMarginLoss, {{"margin", "0.25"}, {"grow_epochs", "3"}});
        append(g, T::Adam);
        const std::string name = raw ? "raw" : feature == T::Spectrogram ? "spec" :
                                 feature == T::MelSpectrogram ? "mel" : "mfcc";
        const auto code = generate(g);
        Check(Contains(code, "def train_audio(") && Contains(code, "\"sample_rate\": 8000") &&
              Contains(code, raw ? "\"max_samples\": 64" : "\"max_samples\": 0") &&
              !Contains(code, "The code does not do them"), name + " speaker training from paths");
        emit(name, code);
        g.nodes[0].parameters["audio_clip_mode"] = "random";
        Check(Contains(generate(g), "\"clip_mode\": \"random\""), name + " preserves random clip mode");
        g.nodes[0].parameters["audio_clip_mode"] = "head";
        g.nodes[0].parameters["max_duration"] = "1e10";
        Check(Contains(generate(g), "indexable clip"), "guard before narrowing the clip cap");
        if (!raw) {
            g.nodes[0].parameters["audio_clip_mode"] = "whole";
            g.nodes[1].parameters["deltas"] = "delta";
            Check(Contains(generate(g), "\"deltas\": \"delta\""), name + " exports first differences");
            g.nodes[1].parameters["delta_win_length"] = "2";
            Check(!Contains(generate(g), "def train_audio("), "reject a bad delta window");
        }
    }

    Graph a;
    prev = a.Add(T::DataInput, "Recordings", {{"file_category", "audio"}, {"sample_rate", "8000"},
                                              {"audio_clip_mode", "random"}, {"max_duration", "0.008"}});
    append(a, T::DataSplit, {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"},
                             {"stratified", "true"}, {"shuffle", "true"}, {"seed", "37"}});
    append(a, T::DataLoader, {{"batch_size", "3"}, {"epochs", "2"}, {"validation_freq", "2"},
                              {"shuffle", "true"}, {"seed", "11"}});
    const int loader = prev;
    append(a, T::AudioAugmentation, {{"gain_probability", "1"}, {"gain_min_db", "6"}, {"gain_max_db", "6"},
                                    {"noise_probability", "0"}, {"freq_mask_probability", "1"}, {"freq_masks", "1"},
                                    {"freq_mask_bins", "4"}, {"time_mask_probability", "1"}, {"time_masks", "1"},
                                    {"time_mask_frames", "5"}});
    append(a, T::MelSpectrogram, {{"n_fft", "32"}, {"hop_length", "8"}, {"n_mels", "6"}, {"scale", "linear"}});
    append(a, T::Normalize, {{"statistics", "per_bin"}});
    append(a, T::GRU, {{"hidden_size", "4"}, {"return_sequences", "true"}});
    append(a, T::AttentivePool, {{"attention_size", "5"}});
    append(a, T::CosineDense, {{"classes", "typed"}, {"num_classes", "3"}, {"scale", "7"}});
    append(a, T::AngularMarginLoss, {{"margin", "0.25"}, {"grow_epochs", "3"}});
    a.Connect(loader, prev, 1, 1);
    append(a, T::Adam);
    const auto script = generate(a);
    Check(Contains(script, "def train_audio(") && Contains(script, "\"statistics\": \"per_bin\"") &&
          Contains(script, "\"split_seed\": 37") && Contains(script, "\"seed\": 11"),
          "export audio split, loader labels, pre-feature gain, normalization and masks");
    emit("pipeline", script);
    a.nodes[3].parameters["applies_to"] = "all";
    emit("all_parts", generate(a));
    auto invalid = a;
    invalid.nodes[1].parameters["val_ratio"] = "-0.1";
    Check(Contains(generate(invalid), "split ratios"), "refuse a negative audio split");
    invalid = a;
    invalid.nodes[5].parameters = {{"statistics", "same"}, {"std", "0"}};
    Check(Contains(generate(invalid), "Normalize std"), "refuse an invalid audio divisor");
    invalid = a;
    invalid.nodes[3].parameters["gain_probability"] = "1.1";
    Check(!Contains(generate(invalid), "def train_audio("), "refuse an invalid augmentation probability");
    invalid = a;
    invalid.nodes[3].parameters["gain_max_db"] = "1000";
    Check(Contains(generate(invalid), "Float32 multiplier"), "block finite gain that overflows the device multiplier");
    invalid = a;
    invalid.nodes[3].parameters["snr_min_db"] = "-1000";
    Check(Contains(generate(invalid), "Float32 multiplier"), "block finite noise ratios that overflow on device");
    invalid = a;
    invalid.nodes[2].parameters["weighted_sampler"] = "true";
    Check(Contains(generate(invalid), "ordinary batches"), "do not silently ignore weighted sampling");
    invalid = a;
    invalid.links[invalid.links.size() - 2].from_pin = a.Node(loader).outputs[0].id;
    Check(!Contains(generate(invalid), "def train_audio("), "require the loader label pin");

    auto scene = a;
    auto& params = scene.nodes[3].parameters;
    params["recorded_noise_probability"] = "1";
    params["room_probability"] = "1";
    params["recorded_snr_min_db"] = params["recorded_snr_max_db"] = "12";
    params["time_mask_probability"] = params["freq_mask_probability"] = "0";
    auto& mel = scene.nodes[4].parameters;
    mel["scale"] = "pcen";
    mel["pcen_time_constant"] = "0.2";
    mel["preemphasis"] = "0.97";
    mel["deltas"] = "delta_delta";
    mel["delta_win_length"] = "7";
    mel["rms"] = mel["zero_crossings"] = mel["spectral_centroid"] = "true";
    mel["spectral_bandwidth"] = mel["spectral_rolloff"] = "true";
    mel["rolloff_share"] = "0.9";
    const int noise = scene.Add(T::DataInput, "Noise", {{"file_category", "audio"}, {"dataset_name", "field"}});
    const int rooms = scene.Add(T::DataInput, "Rooms", {{"file_category", "audio"}, {"dataset_name", "responses"}});
    scene.Connect(noise, scene.nodes[3].id, 0, 1);
    scene.Connect(rooms, scene.nodes[3].id, 0, 2);
    const auto connected = generate(scene);
    Check(Contains(connected, "\"recorded_noise_probability\": 1") && Contains(connected, "\"room_probability\": 1") &&
          Contains(connected, "\"input_size\": 23") && Contains(connected, "\"delta_win_length\": 7") &&
          Contains(connected, "\"scale\": \"pcen\""), "carry recording pins and all extra feature settings");
    emit("sources", connected);
    invalid = scene;
    invalid.Connect(rooms, invalid.nodes[3].id, 0, 1);
    Check(Contains(generate(invalid), "just one Data Input"), "reject duplicate recording sources");
    invalid = scene;
    invalid.nodes[0].parameters["dataset_name"] = "field";
    Check(Contains(generate(invalid), "main dataset"), "keep held-out examples out of noise recordings");
    invalid = scene;
    invalid.nodes[4].parameters["pcen_epsilon"] = "0";
    Check(!Contains(generate(invalid), "def train_audio("), "reject invalid PCEN before executing Python");
    invalid = a;
    invalid.nodes[3].parameters["rooms"] = "made";
    invalid.nodes[3].parameters["room_probability"] = "1";
    const auto made = generate(invalid);
    Check(Contains(made, "\"rooms\": \"made\""), "generated rooms need no recording input");
    emit("made", made);

    if (dump) {
        // Compare Python's partition and draw decisions with the native routines.
        const std::vector<uint32_t> ids{2, 1, 0, 2, 0, 1, 0, 2, 1, 2, 0, 1};
        const std::vector<int64_t> groups{4, 1, 4, 8, -1, 2, 8, 3, 3, 2, 7, 1};
        const auto parts = cyxwiz::AssignSplitPartitions(ids.size(), ids, 0.6f, 0.2f, 0.2f, true, 37);
        const auto grouped = cyxwiz::AssignGroupedSplitPartitions(groups, 0.6f, 0.2f, 0.2f, true, 37);
        const auto defaults = cyxwiz::AssignSplitPartitions(ids.size(), {}, 0.8f, 0.1f, 0.1f, true, 42);
        const auto epoch = cyxwiz::TrainingEpochSeed(11, 1);
        const uint64_t round = (uint64_t(11 ^ 0x9E3779B9u) << 32) | uint32_t(epoch ^ (epoch >> 32));
        std::vector<int> order;
        for (size_t i = 0; i < parts.size(); ++i)
            if (!parts[i]) order.push_back(static_cast<int>(i));
        std::mt19937 rng(static_cast<uint32_t>(epoch));
        cyxwiz::portable::Shuffle(order.begin(), order.end(), rng);
        cyxwiz::audio::training::Spans bins, frames;
        const auto key = cyxwiz::audio::training::Key(round, 0);
        cyxwiz::audio::training::DrawMasks(key, false, 1, 1, 4, 6, bins);
        cyxwiz::audio::training::DrawMasks(key, true, 1, 1, 5, 9, frames);
        emit("audio_reference", nlohmann::json{
            {"defaults", defaults}, {"masked_bins", bins}, {"masked_frames", frames},
            {"labels", ids}, {"groups", groups}, {"parts", parts}, {"grouped", grouped.partitions},
            {"epoch_order", order}, {"round", round}, {"start", cyxwiz::audio::training::CropStart(39, true, round, 0)}
        }.dump());
    }
}

void CheckSequenceTrainingExport(bool dump) {
    using T = gui::NodeType;
    const auto exported = [](const Graph& graph) {
        return cyxwiz::ExportGraphCode(graph.nodes, graph.links, cyxwiz::CodeFramework::PyCyxWiz).code;
    };
    for (auto type : {T::LSTM, T::GRU, T::RNN}) {
        const std::string cell = type == T::LSTM ? "lstm" : type == T::GRU ? "gru" : "rnn";
        Graph g;
        int prev = g.Add(T::DataInput, "Frames", {{"shape", "[5,3]"}});
        auto append = [&](T kind, std::map<std::string, std::string> params) {
            const int id = g.Add(kind, "Stage", std::move(params));
            g.Connect(prev, id);
            prev = id;
        };
        append(type, {{"hidden_size", "4"}, {"return_sequences", "true"}, {"bidirectional", "true"}});
        append(T::AttentivePool, {{"attention_size", "5"}});
        append(T::CosineDense, {{"classes", "typed"}, {"num_classes", "3"}, {"scale", "7"}});
        append(T::AngularMarginLoss, {{"margin", "0.25"}, {"grow_epochs", "3"}});
        append(T::Adam, {{"learning_rate", "0.003"}});
        const auto code = exported(g);
        Check(Contains(code, "\"cell\": \"" + cell + "\"") && Contains(code, "\"grow_epochs\": 3") &&
                  Contains(code, "self.network.add_attentive_pool(") && Contains(code, "cx.AngularMarginLoss("),
              cell + " masked speaker chain with margin schedule");
        auto last = Recurrent(type, "false", T::MSELoss);
        last.nodes[1].parameters["bidirectional"] = "true";
        if (dump) {
            const auto last_code = exported(last);  // Finish compiler logging before writing either script.
            std::cout << "BEGIN " << cell << "\n" << code << "\nEND " << cell << "\n" << std::flush;
            std::cout << "BEGIN " << cell << "_last\n" << last_code << "\nEND " << cell << "_last\n" << std::flush;
        }
        g.nodes[1].parameters["hidden_size"] = "2147483647";
        Check(Contains(exported(g), "too wide"), "reject bidirectional width overflow");
        g.nodes[1].parameters["hidden_size"] = "4";
        g.nodes[1].parameters["return_sequences"] = "false";
        Check(Contains(exported(g), "Enable return_sequences"), "reject a pooled scalar");
        g.nodes[1].parameters["return_sequences"] = "true";
        g.links.back().from_pin = -1;
        Check(!Contains(exported(g), "class GeneratedModel"), "a wrong optimizer wire cannot become a speaker chain");
    }
}

void CheckRecurrentAndLoss() {
    const std::string last_step = "x = x[:, -1, :]  # return_sequences=false: the last time step";
    for (const auto type : {gui::NodeType::LSTM, gui::NodeType::GRU, gui::NodeType::RNN}) {
        const std::string name = type == gui::NodeType::LSTM ? "LSTM" : type == gui::NodeType::GRU ? "GRU" : "RNN";
        Check(Contains(PyTorchOf(Recurrent(type, "false", gui::NodeType::MSELoss)), last_step),
              name + " without return_sequences: the last time step goes on");
        Check(!Contains(PyTorchOf(Recurrent(type, "true", gui::NodeType::MSELoss)), last_step),
              name + " with return_sequences: the whole sequence goes on");
        // Bidirectional: forward after the last step, reverse after the first
        // (PyTorch's h_n[-2], h_n[-1]), as the Engine's module gives.
        Graph bi = Recurrent(type, "false", gui::NodeType::MSELoss);
        bi.nodes[1].parameters["bidirectional"] = "true";
        const std::string bi_code = PyTorchOf(bi);
        Check(Contains(bi_code, "x = torch.cat([h_n[-2], h_n[-1]], dim=1)  # return_sequences=false: forward after "
                                "the last step, reverse after the first") &&
                  !Contains(bi_code, last_step),
              name + " bidirectional without return_sequences: the forward last step and the reverse first step");

        const auto pycyxwiz = [](const Graph& g) {
            return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyCyxWiz).code;
        };
        const std::string cx_last = pycyxwiz(Recurrent(type, "false", gui::NodeType::MSELoss));
        Check(Contains(cx_last, "\"return_sequences\": 0") && Contains(cx_last, "self.network.train_batch(") &&
                  Contains(cx_last, "self.network.add_linear(width") && Contains(cx_last, "cx.MSELoss()") &&
                  !Contains(cx_last, "loss.backward()"),
              name + " PyCyxWiz final-step regression uses the native trainable sequence module and MSE");
        const std::string cx_all = pycyxwiz(Recurrent(type, "true", gui::NodeType::MSELoss));
        Check(Contains(cx_all, "= self.layer0.forward(") && Contains(cx_all, "= self.layer1.forward(") &&
                  !Contains(cx_all, "# return_sequences=false") && Contains(cx_all, "# Forward only.") &&
                  !Contains(cx_all, "loss.backward()"),
              name + " PyCyxWiz with return_sequences: every step goes on");
        const std::string cx_bi = pycyxwiz(bi);
        Check(Contains(cx_bi, "\"bidirectional\": 1") && Contains(cx_bi, "\"return_sequences\": 0"),
              name + " PyCyxWiz bidirectional last-step readout delegates to the native module");
    }

    const std::string mse = PyTorchOf(Recurrent(gui::NodeType::GRU, "false", gui::NodeType::MSELoss));
    Check(Contains(mse, "criterion = nn.MSELoss(reduction='mean')"), "MSE loss node: nn.MSELoss");
    Check(Contains(mse, "loss = criterion(output, target.view_as(output))"),
          "MSE: the target takes the output's shape (no [batch, batch] broadcast)");
    Check(!Contains(mse, "CrossEntropyLoss"), "MSE: no cross-entropy criterion");

    const std::string huber =
        PyTorchOf(Recurrent(gui::NodeType::GRU, "false", gui::NodeType::HuberLoss, {{"beta", "0.5"}}));
    Check(Contains(huber, "criterion = nn.HuberLoss(reduction='mean', delta=0.5)"), "Huber: its delta");

    const std::string ce = PyTorchOf(Recurrent(gui::NodeType::GRU, "false", gui::NodeType::CrossEntropyLoss,
                                               {{"label_smoothing", "0.1"}, {"ignore_index", "0"}}));
    Check(Contains(ce, "criterion = nn.CrossEntropyLoss(reduction='mean', ignore_index=0, label_smoothing=0.1)") &&
              Contains(ce, "loss = criterion(output, target)"),
          "cross-entropy: ignore_index and label_smoothing, integer targets as they are");

    // A per-token head: [batch, seq, classes] against [batch, seq] targets,
    // the loss over every token.
    Graph tagger;
    const int tokens = tagger.Add(gui::NodeType::DataInput, "Data", {{"shape", "[6,3]"}});
    const int lstm = tagger.Add(gui::NodeType::LSTM, "Recurrent",
                                {{"input_size", "3"}, {"hidden_size", "5"}, {"return_sequences", "true"}});
    const int tags = tagger.Add(gui::NodeType::TimeDistributed, "Tags", {{"units", "4"}});
    const int token_loss = tagger.Add(gui::NodeType::CrossEntropyLoss, "Loss", {{"ignore_index", "-100"}});
    const int tagger_opt = tagger.Add(gui::NodeType::Adam, "Adam");
    tagger.Connect(tokens, lstm);
    tagger.Connect(lstm, tags);
    tagger.Connect(tags, token_loss);
    tagger.Connect(token_loss, tagger_opt);
    Check(Contains(PyTorchOf(tagger), "loss = criterion(output.flatten(0, -2), target.flatten())"),
          "a per-token head: the cross-entropy over every token");

    const std::string bce = PyTorchOf(Recurrent(gui::NodeType::GRU, "false", gui::NodeType::BCEWithLogits,
                                                {{"pos_weight", "3.0"}}));
    Check(Contains(bce, "criterion = nn.BCEWithLogitsLoss(reduction='mean', pos_weight=torch.tensor(3.0))") &&
              Contains(bce, "loss = criterion(output, target.view_as(output).float())"),
          "BCE with logits: pos_weight, float targets shaped like the output");

    Graph reshaped;
    const int flat = reshaped.Add(gui::NodeType::DataInput, "Data", {{"shape", "[18]"}});
    const int steps = reshaped.Add(gui::NodeType::Reshape, "Steps", {{"shape", "6,3"}});
    const int over_steps = reshaped.Add(gui::NodeType::GRU, "Over the steps", {{"hidden_size", "4"}});
    reshaped.Connect(flat, steps);
    reshaped.Connect(steps, over_steps);
    Check(Contains(PyTorchOf(reshaped), "x = x.reshape(x.size(0), *[6, 3])"),
          "Reshape: the per-sample shape, the batch first (it was left out of the forward)");

    auto focal_graph = Recurrent(gui::NodeType::GRU, "false", gui::NodeType::FocalLoss);
    focal_graph.nodes.at(2).parameters["units"] = "3";
    const std::string focal = PyTorchOf(focal_graph);
    Check(Contains(focal, "criterion = FocalLoss(alpha=0.25, gamma=2, reduction='mean')") &&
              !Contains(focal, "criterion = None"),
          "GRU classification exports its Focal Loss criterion");

    const Graph preference = Recurrent(gui::NodeType::GRU, "false", gui::NodeType::PreferencePairLoss);
    Check(Contains(PyTorchOf(preference), "criterion = None  # Loss: preference tuning (DPO) is not exported"),
          "preference loss: no criterion, said so (not a silent cross-entropy)");
    for (const auto framework :
         {cyxwiz::CodeFramework::TensorFlow, cyxwiz::CodeFramework::Keras, cyxwiz::CodeFramework::PyCyxWiz}) {
        const std::string code = cyxwiz::ExportGraphCode(preference.nodes, preference.links, framework).code;
        if (framework == cyxwiz::CodeFramework::PyCyxWiz) {
            Check(Contains(code, "# Loss: preference tuning (DPO) is not exported.") &&
                      Contains(code, "# Forward only.") && !Contains(code, "cx.CrossEntropyLoss(") &&
                      !Contains(code, "def train("),
                  "PyCyxWiz names the unavailable DPO loss and omits the incorrect training loop");
        } else {
            Check(Contains(code, "# Loss: preference tuning (DPO) is not exported; the cross-entropy below is a placeholder"),
                  "preference loss: the fixed cross-entropy of the other exports is marked a placeholder");
        }
    }
}

// Add broadcasts a size-1 axis as torch does, so its PyTorch line is the
// same whatever the shapes; the width after it is the input's that is not 1
// (a [T, 1] gate per step added to [T, 12] tokens gives 12, not 1).
// A Time Series Window's rows hold one column's steps after another's; the
// model reads them as [steps, columns] before its first LSTM / GRU / RNN.
// Fail-first: no framework wrote that turn, so the layer got the plain row.
void CheckRecurrentOnWindowRows() {
    for (const auto type : {gui::NodeType::LSTM, gui::NodeType::GRU, gui::NodeType::RNN}) {
        Graph g;
        const int data = g.Add(gui::NodeType::DataInput, "Series",
                               {{"file_category", "timeseries"}, {"dataset_name", "series"}, {"label_column", ""}});
        const int window = g.Add(gui::NodeType::TimeSeriesWindow, "Window",
                                 {{"value_col", "value"}, {"feature_cols", "other"}, {"input_width", "6"}, {"label_width", "1"}});
        const int loader = g.Add(gui::NodeType::DataLoader, "Loader");
        const int reader = g.Add(type, "Reader", {{"hidden_size", "4"}});
        const int out = g.Add(gui::NodeType::Dense, "Out", {{"units", "1"}});
        const int loss = g.Add(gui::NodeType::MSELoss, "Loss");
        g.Connect(data, window);
        g.Connect(window, loader);
        g.Connect(loader, reader);
        g.Connect(reader, out);
        g.Connect(out, loss);
        g.Connect(loader, loss, 1, 1);
        const std::string code = PyTorchOf(g);
        Check(Contains(code, "        x = x.reshape(x.size(0), 2, -1).transpose(1, 2)  # each row holds a channel's steps "
                             "after another's: [batch, steps, channels]\n") &&
                  Contains(code, "(input_size=2, hidden_size=4"),
              "a recurrent layer on window rows: the rows turned into 6 steps of 2 columns, input_size 2");
        for (const auto framework : {cyxwiz::CodeFramework::TensorFlow, cyxwiz::CodeFramework::Keras,
                                     cyxwiz::CodeFramework::PyCyxWiz}) {
            const std::string refused = cyxwiz::ExportGraphCode(g.nodes, g.links, framework).code;
            Check(Contains(refused, "rows as time steps, and code export writes that for PyTorch only yet") &&
                      Contains(refused, "Reader reads the data") &&
                      Contains(refused, "raise ValueError"),
                  "another framework refuses it by name instead of handing the layer the plain row");
        }
    }
}

void CheckBroadcastingAdd() {
    const auto tokens_plus = [](const std::string& gate_width) {
        Graph g;
        const int ids = g.Add(gui::NodeType::DataInput, "Ids");
        const int gate = g.Add(gui::NodeType::Embedding, "Gate", {{"num_embeddings", "50"}, {"embedding_dim", gate_width}});
        const int embed = g.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "50"}, {"embedding_dim", "12"}});
        const int add = g.Add(gui::NodeType::Add, "Join");
        const int norm = g.Add(gui::NodeType::LayerNorm, "Norm");
        const int lstm = g.Add(gui::NodeType::LSTM, "Recurrent", {{"hidden_size", "5"}});
        g.Connect(ids, gate);
        g.Connect(ids, embed);
        g.Connect(gate, add, 0, 0);
        g.Connect(embed, add, 0, 1);
        g.Connect(add, norm);
        g.Connect(norm, lstm);
        return PyTorchOf(g);
    };
    const auto add_lines = [](const std::string& code) {
        std::string lines;
        std::istringstream in(code);
        for (std::string line; std::getline(in, line);)
            if (line.find(" + ") != std::string::npos) lines += line + "\n";
        return lines;
    };
    const std::string broadcast = tokens_plus("1");
    const std::string equal = tokens_plus("12");
    Check(!add_lines(equal).empty() && add_lines(broadcast) == add_lines(equal),
          "Add of [T, 1] and [T, 12]: the same PyTorch line as Add of two [T, 12] (torch broadcasts)");
    Check(Contains(broadcast, "nn.LayerNorm(normalized_shape=[12], eps=") &&
              Contains(broadcast, "nn.LSTM(input_size=12, hidden_size=5,"),
          "after a broadcasting Add the width is the input's that is not 1");
    Check(Contains(equal, "nn.LayerNorm(normalized_shape=[12], eps="), "equal widths: the width as before");
}

void CheckBertExport(bool token, bool dump) {
    using T = gui::NodeType;
    using cyxwiz::CodeFramework;
    const auto source = cyxwiz::test::FindRepoRoot() / "examples/cyxgraph/task51_bert_encoder_contracts" /
                        (token ? "bert_token_classifier_contract.cyxgraph" : "bert_sequence_classifier_contract.cyxgraph");
    Graph g;
    std::string error;
    if (!cyxwiz::test::LoadExampleGraph(source, g.nodes, g.links, error))
        throw std::runtime_error(source.string() + ": " + error);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    const auto generate = [&]() {
        return cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, CodeFramework::PyCyxWiz, error, options);
    };
    const auto code = generate();
    if (dump) {
        if (code.empty()) {
            std::cerr << error << '\n';
            ++g_failures;
        }
        std::cout << code;
        return;
    }
    const auto name = source.filename().string();
    Check(error.empty() && Contains(code, "self.network.add_embedding(") &&
              Contains(code, "self.network.add_positional_encoding(") &&
              Contains(code, "self.network.add_transformer_encoder(") && Contains(code, "cx.token_lengths(") &&
              Contains(code, "self.network.train_batch(") && Contains(code, "self.network.backward(") &&
              Contains(code, "self.network.predict("),
          name + " emits the trainable token stack: " + error);
    if (code.empty()) return;
    const auto start = code.find("CONFIG = ") + 9;
    const auto config = nlohmann::json::parse(code.substr(start, code.find("\n}", start) + 2 - start));
    Check(config["bert"]["steps"] == 8 && config["bert"]["vocab"] == 128 && config["input_size"] == 32 &&
              config["bert"]["encoders"][0]["num_heads"] == 4 && config["bert"]["encoders"][0]["dropout"] == 0 &&
              config["units"] == (token ? 5 : 2) && config["tokens"] == int(token) &&
              config["objective"] == "cross_entropy" && config["ignore_index"] == -100 &&
              config["bert"]["pad_id"] == 0 && config["adam"][0] == 0.001f,
          name + " preserves encoder, padding, classifier and Adam properties");
    const auto node = [&](T type) -> gui::MLNode& {
        for (auto& n : g.nodes)
            if (n.type == type) return n;
        throw std::runtime_error("BERT fixture node missing");
    };
    const auto reject = [&](T type, const std::string& key, const std::string& value) {
        auto& n = node(type);
        const auto saved = n.parameters;
        n.parameters[key] = value;
        const auto result = generate();
        Check(result.empty() && !error.empty(), name + " rejects " + n.name + " " + key + "=" + value);
        n.parameters = saved;
    };
    reject(T::TransformerEncoder, "d_model", "35");
    reject(T::Embedding, "num_embeddings", "2147483647");
    reject(T::Embedding, "padding_idx", "0x");
    reject(T::PositionalEncoding, "encoding_type", "learned");
    reject(T::CrossEntropyLoss, "reduction", "sum");
    node(T::CrossEntropyLoss).parameters.erase("class_weight");
    reject(T::CrossEntropyLoss, "class_weights", token ? "1,2,3,4,5" : "1,2");
    reject(T::Adam, "learning_rate", "0.001junk");
    auto& adam = node(T::Adam).parameters;
    adam["lr"] = "0.004";
    const auto exported_rate = [&]() {
        const auto generated = generate();
        const auto mark = generated.find("CONFIG = ");
        if (mark == std::string::npos) return -1.0f;
        const auto first = mark + 9;
        return nlohmann::json::parse(generated.substr(first, generated.find("\n}", first) + 2 - first))
            .at("adam").at(0).get<float>();
    };
    Check(exported_rate() == 0.001f, name + " prefers learning_rate when both keys are set");
    adam.erase("learning_rate");
    Check(exported_rate() == 0.004f, name + " keeps a legacy Adam rate");
    adam.erase("lr");
    adam["learning_rate"] = "0.001";
    if (token) {
        reject(T::TimeDistributed, "tie_embedding", "true");
        node(T::TimeDistributed).parameters.erase("units");
        node(T::TimeDistributed).parameters["out_features"] = "5";
        node(T::CrossEntropyLoss).parameters.erase("ignore_index");
        node(T::DataLoader).parameters["ignore_index"] = "-57";
        const auto inherited = generate();
        Check(error.empty() && Contains(inherited, "\"ignore_index\": -57") && Contains(inherited, "\"units\": 5"),
              name + " honors legacy out_features and the loader's ignored label when omitted at the loss: " + error);
    } else {
        reject(T::TensorIndexSelect, "indices", "0,1");
    }
    for (auto& link : g.links)
        if (link.from_node == node(T::DataLoader).id && link.to_node == node(T::CrossEntropyLoss).id)
            link.from_pin = node(T::DataLoader).outputs.front().id;
    Check(generate().empty() && !error.empty(), name + " refuses data wired to the label pin");

    if (token) {
        Graph unsupported;
        const int input = unsupported.Add(T::DataInput, "States", {{"shape", "[8,32]"}});
        const int scores = unsupported.Add(T::TimeDistributed, "Unrouted tags", {{"units", "5"}});
        unsupported.Connect(input, scores);
        unsupported.Connect(scores, unsupported.Add(T::Output, "Scores"));
        const auto missing = cyxwiz::ExportGraphCodeChecked(unsupported.nodes, unsupported.links,
                                                            CodeFramework::PyCyxWiz, error, options);
        Check(missing.empty() && Contains(error, "Unrouted tags"),
              "an unhandled token head fails by name instead of returning its input");
    }
}

void CheckIndexSelectExport(bool dump, gui::NodeType objective = gui::NodeType::Output) {
    using T = gui::NodeType;
    const auto generate = [](const std::string& axis, const std::string& index, const std::string& squeeze,
                             std::string& error, bool classifier = false,
                             cyxwiz::CodeFramework framework = cyxwiz::CodeFramework::PyCyxWiz,
                             const std::string& shape = "[3,5]", T loss_type = T::CrossEntropyLoss) {
        Graph g;
        const int data = g.Add(T::DataInput, "Steps", {{"shape", shape}});
        const int pick = g.Add(T::TensorIndexSelect, "Pick step", {{"dim", axis}, {"indices", index}});
        const int vector = g.Add(T::Squeeze, "Vector", {{"dim", squeeze}});
        g.Connect(data, pick);
        g.Connect(pick, vector);
        if (classifier) {
            const int head = g.Add(T::Dense, "Classes", {{"units", "2"}});
            const int loss = g.Add(loss_type, "Loss");
            g.Connect(vector, head);
            g.Connect(head, loss);
            g.Connect(loss, g.Add(T::Adam, "Adam", {{"learning_rate", "0.003"}}));
        } else {
            g.Connect(vector, g.Add(T::Output, "Selected"));
        }
        cyxwiz::CodeExportOptions options;
        options.timestamp = false;
        return cyxwiz::ExportGraphCodeChecked(g.nodes, g.links, framework, error, options);
    };
    std::string error;
    const auto code = generate("0", " [ +01 ] ", "0", error, objective != T::Output,
                               cyxwiz::CodeFramework::PyCyxWiz, "[3,5]", objective);
    if (dump) {
        if (code.empty()) {
            std::cerr << error << "\n";
            ++g_failures;
        }
        std::cout << code;
        return;
    }
    const auto config = [](const std::string& source) {
        const auto start = source.find("CONFIG = ");
        if (start == std::string::npos) return nlohmann::json::object();
        const auto first = start + 9;
        const auto last = source.find("\n}", first);
        if (last == std::string::npos) return nlohmann::json::object();
        return nlohmann::json::parse(source.substr(first, last - first + 2));
    };
    auto selection = config(code)["selection"];
    Check(error.empty() && selection["axis"] == 0 && selection["indices"] == nlohmann::json::array({1}) &&
              selection["output"] == nlohmann::json::array({5}) && Contains(code, ".add_index_select(") &&
              Contains(code, ".add_reshape("),
          "PyCyxWiz selects and squeezes a sample step, preserving the batch: " + error);
    Check(Contains(code, "self.network.backward(gradient)") && !Contains(code, "def train(") &&
              !Contains(code, "loss.backward()"),
          "selection alone exposes the native backward pass without inventing a loss");
    const auto negative = generate("-2", "-1", "-1", error);
    auto last = config(negative)["selection"];
    Check(error.empty() && last["axis"] == 0 && last["indices"] == nlohmann::json::array({-1}) &&
              last["output"] == nlohmann::json::array({5}),
          "negative axes and squeeze-all apply only to sample dimensions");
    const auto train = generate("0", "1", "0", error, true);
    auto settings = config(train);
    Check(error.empty() && settings["input_size"] == 5 && settings["units"] == 2 &&
              settings["objective"] == "cross_entropy" && Contains(train, "self.network.train_batch(") &&
              Contains(train, "one class label per sample") && !Contains(train, "loss.backward()"),
          "the selected token trains through native Dense, Cross Entropy and Adam: " + error);
    const auto regression = generate("0", "1", "0", error, true, cyxwiz::CodeFramework::PyCyxWiz, "[3,5]", T::MSELoss);
    Check(error.empty() && config(regression)["objective"] == "mse" && Contains(regression, "cx.MSELoss()") &&
              Contains(regression, "self.network.train_batch("),
          "selected vectors support regression with MSE and Adam: " + error);
    Check(generate("0", "1,2", "0", error, true).empty() && Contains(error, "Vector"),
          "Squeeze cannot remove a two-step axis");
    Check(generate("0", "3", "0", error).empty() && Contains(error, "Pick step"),
          "out-of-range selection is refused before generating code");
    Check(generate("0", "0", "0", error, true, cyxwiz::CodeFramework::PyCyxWiz, "[1,1073741824]").empty() &&
              Contains(error, "weight count"),
          "the selected vector must fit the Dense weight product");
    Check(generate("0", "1oops", "0", error).empty() && Contains(error, "Pick step") &&
              Contains(error, "indices"),
          "a malformed selection is refused by node name");
    for (auto target : {cyxwiz::CodeFramework::TensorFlow, cyxwiz::CodeFramework::Keras})
        Check(generate("0", "1", "0", error, false, target).empty() && Contains(error, "Pick step"),
              "an unsupported selection is named instead of being dropped");
}

// Unsqueeze: the node's dim counts a sample's axes (the compiler's rule),
// torch's the batch first, so a dim of 0 or more is one more in the export.
void CheckUnsqueeze() {
    const auto with_dim = [](const std::string& dim) {
        Graph g;
        const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[8]"}});
        const int hidden = g.Add(gui::NodeType::Dense, "Hidden", {{"units", "4"}});
        const int axis = g.Add(gui::NodeType::Unsqueeze, "Axis", {{"dim", dim}});
        const int head = g.Add(gui::NodeType::TimeDistributed, "Head", {{"units", "1"}});
        g.Connect(data, hidden);
        g.Connect(hidden, axis);
        g.Connect(axis, head);
        return PyTorchOf(g);
    };
    const std::string first = with_dim("0");
    Check(Contains(first, "        x = self.layer0(x)\n        x = x.unsqueeze(1)  # the node's dim 0, counted after "
                          "the batch\n        x = self.layer1(x)\n") &&
              !Contains(first, "does not write"),
          "Unsqueeze dim 0: written as unsqueeze(1), between the layers it joins");
    Check(Contains(with_dim("-1"), "        x = x.unsqueeze(-1)  # the node's dim -1, counted after the batch\n"),
          "Unsqueeze dim -1: the same axis in torch");
    Check(Contains(with_dim("one"), "Axis: dim must be a whole number, not \\'one\\'"),
          "a dim that is not a number: refused, naming the node");
}

// The committed graphs' export (TOFIX233 A): the width a layer reads comes
// from the graph, the frameworks' own spellings, and a graph with no model.
void CheckWidthsAndNoModel() {
    Graph text;
    const int ids = text.Add(gui::NodeType::DataInput, "Ids");
    const int embed = text.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "50"}, {"embedding_dim", "12"}});
    const int drop = text.Add(gui::NodeType::Dropout, "Drop", {{"rate", "0.1"}});
    const int norm = text.Add(gui::NodeType::LayerNorm, "Norm");
    const int lstm = text.Add(gui::NodeType::LSTM, "Recurrent", {{"hidden_size", "5"}});
    text.Connect(ids, embed);
    text.Connect(embed, drop);
    text.Connect(drop, norm);
    text.Connect(norm, lstm);
    const std::string pytorch = PyTorchOf(text);
    Check(Contains(pytorch, "nn.LayerNorm(normalized_shape=[12], eps="),
          "LayerNorm AUTO: the embedding's width, through Dropout");
    Check(Contains(pytorch, "nn.LSTM(input_size=12, hidden_size=5,"),
          "recurrent input_size: the width the graph gives it (the node has none)");
    Check(!Contains(pytorch, "LazyLayerNorm"), "no lazy LayerNorm helper where every width is known (the text as before)");
    const std::string pycyxwiz =
        cyxwiz::ExportGraphCode(text.nodes, text.links, cyxwiz::CodeFramework::PyCyxWiz).code;
    Check(Contains(pycyxwiz, "cx.LSTM(input_size=12,") && Contains(pycyxwiz, "bidirectional=False"),
          "PyCyxWiz: the same width, and a Python bool when bidirectional is not set");

    Graph rows;
    const int data = rows.Add(gui::NodeType::DataInput, "Data");  // its width set by preprocessing
    const int rows_norm = rows.Add(gui::NodeType::LayerNorm, "Norm");
    const int head = rows.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
    rows.Connect(data, rows_norm);
    rows.Connect(rows_norm, head);
    const std::string lazy = PyTorchOf(rows);
    Check(Contains(lazy, "LazyLayerNorm(eps=1e-5, elementwise_affine=True)") &&
              Contains(lazy, "class LazyLayerNorm(nn.modules.lazy.LazyModuleMixin, nn.LayerNorm):"),
          "LayerNorm AUTO on the data's width: read on the first forward pass, as nn.LazyLinear");

    Graph simple;
    const int steps = simple.Add(gui::NodeType::DataInput, "Steps", {{"shape", "[6,3]"}});
    const int rnn = simple.Add(gui::NodeType::RNN, "RNN",
                               {{"hidden_size", "4"}, {"nonlinearity", "Tanh"}, {"bidirectional", "true"}});
    simple.Connect(steps, rnn);
    const std::string rnn_code = PyTorchOf(simple);
    Check(Contains(rnn_code, "nn.RNN(input_size=3, hidden_size=4,"),
          "recurrent input_size from the data's shape: [steps, features]");
    Check(Contains(rnn_code, "nonlinearity='tanh'"), "an RNN's activation in the case torch takes");
    Check(Contains(rnn_code, "bidirectional=True, dropout=0.0)"), "a bidirectional RNN stays bidirectional, its dropout written");

    // Audio features reach a recurrent layer as [batch, frames, bins]: its
    // input_size is the feature node's width, through Normalize and Audio
    // Augmentation (fail-first: 512, the writer's default, whatever the node
    // gave).
    for (const auto& [type, params, width, what] :
         std::vector<std::tuple<gui::NodeType, std::map<std::string, std::string>, std::string, std::string>>{
             {gui::NodeType::MFCC, {{"n_mfcc", "13"}, {"n_mels", "40"}}, "13", "MFCC: its coefficients"},
             {gui::NodeType::MelSpectrogram, {{"n_mels", "64"}}, "64", "Mel Spectrogram: its bands"},
             {gui::NodeType::Spectrogram, {{"n_fft", "256"}}, "129", "Spectrogram: n_fft / 2 + 1 bins"},
             {gui::NodeType::MFCC, {}, "40", "MFCC with no settings: torchaudio's 40 coefficients"},
             {gui::NodeType::MFCC, {{"n_mfcc", "13"}, {"deltas", "delta_delta"}}, "39",
              "MFCC with deltas and delta-deltas: 3 x 13"},
             {gui::NodeType::MelSpectrogram, {{"n_mels", "64"}, {"deltas", "delta"}}, "128", "Mel Spectrogram with deltas"},
             {gui::NodeType::MelSpectrogram, {{"n_mels", "64"}, {"rms", "true"}, {"spectral_centroid", "true"}}, "66",
              "Mel Spectrogram with two extra values a frame"},
             {gui::NodeType::KaldiFilterbank, {{"n_mels", "40"}}, "40", "Kaldi Filterbank: its bands"},
             {gui::NodeType::Chroma, {}, "12", "Chroma: its classes"}}) {
        Graph clips;
        const int input = clips.Add(gui::NodeType::DataInput, "Clips", {{"file_category", "audio"}});
        const int trim = clips.Add(gui::NodeType::VoiceActivity, "Trim");
        const int feature = clips.Add(type, "Feature", params);
        const int augment = clips.Add(gui::NodeType::AudioAugmentation, "Augment");
        const int scale = clips.Add(gui::NodeType::Normalize, "Scale", {{"statistics", "per_bin"}});
        const int gru = clips.Add(gui::NodeType::GRU, "GRU", {{"hidden_size", "8"}});
        clips.Connect(input, trim);
        clips.Connect(trim, feature);
        clips.Connect(feature, augment);
        clips.Connect(augment, scale);
        clips.Connect(scale, gru);
        Check(Contains(PyTorchOf(clips), "nn.GRU(input_size=" + width + ", hidden_size=8,"),
              "recurrent input_size after audio features, Augmentation and Normalize: " + what);
    }

    Graph analysis;
    const int table = analysis.Add(gui::NodeType::DataInput, "Table", {{"shape", "[4]"}});
    const int pca = analysis.Add(gui::NodeType::PCANode, "PCA");
    analysis.Connect(table, pca);
    Check(Contains(PyTorchOf(analysis), "raise ValueError('the graph has no model layers"),
          "a data or analysis pipeline: no model to write, said so (not an empty model and a failing optimizer)");
}

// What a run does to the recordings before the model (TOFIX251 251.21a): not
// written, and said above the code with each step's settings; the noise and room
// recordings are no input of the model.
void CheckAudioSteps() {
    const auto clips = [](bool recordings) {
        Graph g;
        const int input = g.Add(gui::NodeType::DataInput, "Clips", {{"file_category", "audio"}});
        const int noise = recordings ? g.Add(gui::NodeType::DataInput, "Street\nimport os", {{"file_category", "audio"}}) : 0;
        const int scale = g.Add(gui::NodeType::Normalize, "Scale", {{"statistics", "per_bin"}});
        const int feature = g.Add(gui::NodeType::MelSpectrogram, "Mel", {{"n_mels", "64"}, {"scale", "pcen"}});
        const int augment = g.Add(gui::NodeType::AudioAugmentation, "Augment", {{"rooms", "made"}});
        const int trim = g.Add(gui::NodeType::VoiceActivity, "Trim", {{"remove", "all"}});
        const int gru = g.Add(gui::NodeType::GRU, "GRU", {{"hidden_size", "8"}});
        const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
        g.Connect(input, trim);
        g.Connect(trim, augment);
        g.Connect(augment, feature);
        g.Connect(feature, scale);
        g.Connect(scale, gru);
        g.Connect(gru, head);
        if (recordings) g.Connect(noise, augment, 0, 1);
        cyxwiz::CodeExportOptions options;
        options.timestamp = false;
        return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    };
    const std::string plain = clips(false), noisy = clips(true);
    const std::string head = plain.substr(0, plain.find("# - Normalize"));
    Check(Contains(head, "# named has its default.\n# - Voice Activity 'Trim': remove = all\n"
                         "# - Audio Augmentation 'Augment' (training clips only): rooms = made\n"
                         "# - Mel Spectrogram 'Mel': ") &&
              Contains(head, "n_mels = 64") && Contains(head, "scale = pcen") &&
              Contains(plain, "\n# - Normalize 'Scale': statistics = per_bin\n"),
          "the steps before the model, in the run's order, with the settings that are not their defaults: " + head);
    // The noise recordings change the comment alone: one forward input, the same model.
    std::string expected = plain;
    const std::string made = "rooms = made\n";
    expected.replace(expected.find(made), made.size(), "rooms = made; its Noise pin reads 'Street import os'\n");
    Check(Contains(plain, "nn.GRU(input_size=64") && noisy == expected,
          "the recordings of a Noise pin are no input of the model, and their name stays on its line");
    Check(!Contains(PyTorchOf(Mlp()), "recordings"), "a graph without audio says nothing of it");

    // The filter that chooses the recordings, then the steps on whole ones in the graph's order.
    const auto before = cyxwiz::GetGraphCompilerDatasetHooks();
    auto hooks = before;
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "audio") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    for (const bool level_first : {false, true}) {
        Graph g;
        const int level = g.Add(gui::NodeType::EvenLevel, "Level", {{"level_db", "-20"}});
        const int gru = g.Add(gui::NodeType::GRU, "GRU", {{"hidden_size", "8"}});
        const int trim = g.Add(gui::NodeType::VoiceActivity, "Trim");
        const int keep = g.Add(gui::NodeType::FilterRows, "Loud", {{"condition", "level_db >= -35"}});
        const int input = g.Add(gui::NodeType::DataInput, "Clips", {{"file_category", "audio"}});
        const int split = g.Add(gui::NodeType::DataSplit, "Split");
        const int loader = g.Add(gui::NodeType::DataLoader, "Loader");
        const int feature = g.Add(gui::NodeType::MelSpectrogram, "Mel", {{"n_mels", "64"}});
        const int scores = g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
        g.Connect(input, keep);
        g.Connect(keep, split);
        g.Connect(split, loader);
        g.Connect(loader, level_first ? level : trim);
        g.Connect(level_first ? level : trim, level_first ? trim : level);
        g.Connect(level_first ? trim : level, feature);
        g.Connect(feature, gru);
        g.Connect(gru, scores);
        const std::string code = PyTorchOf(g);
        const std::string filter = "# - Row Filter 'Loud': condition = level_db >= -35\n";
        const std::string even = "# - Even Out the Level 'Level': level_db = -20\n", silence = "# - Voice Activity 'Trim'\n";
        Check(Contains(code, filter + (level_first ? even + silence : silence + even) + "# - Mel Spectrogram 'Mel': n_mels = 64\n") &&
                  Contains(code, "nn.GRU(input_size=64"),
              std::string("a Row Filter over the recordings and Even Out the Level are named, ") +
                  (level_first ? "before" : "after") + " the Voice Activity as the graph has them: " +
                  code.substr(0, code.find("import")));
    }
    cyxwiz::SetGraphCompilerDatasetHooks(before);
}

// Branches and image layers (ORA-20, ORA-26): a residual block, a pool.
void CheckBranchesAndImages() {
    const std::string chain = PyTorchOf(Mlp());
    const std::regex saved_tensor("\n        v[0-9]+ = ");
    Check(!std::regex_search(chain, saved_tensor), "a plain chain keeps no named tensors (its code as before)");

    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[60]"}});
    const int image = g.Add(gui::NodeType::Reshape, "Image", {{"shape", "6,5,2"}});
    const int stem = g.Add(gui::NodeType::Conv2D, "Stem",
                           {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "same"}, {"stride", "1"}});
    const int conv = g.Add(gui::NodeType::Conv2D, "Conv", {{"filters", "4"}, {"kernel_size", "5"}, {"padding", "valid"}});
    const int norm = g.Add(gui::NodeType::BatchNorm, "Norm");
    const int pool = g.Add(gui::NodeType::MaxPool2D, "Pool", {{"pool_size", "3"}, {"stride", "1"}, {"padding", "1"}});
    const int add = g.Add(gui::NodeType::Add, "Residual");
    const int flat = g.Add(gui::NodeType::Flatten, "Flatten");
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
    g.Connect(data, image);
    g.Connect(image, stem);
    g.Connect(stem, conv);
    g.Connect(conv, norm);
    g.Connect(norm, pool);
    g.Connect(pool, add, 0, 0);
    g.Connect(stem, add, 0, 1);
    g.Connect(add, flat);
    g.Connect(flat, head);
    const std::string code = PyTorchOf(g);
    Check(Contains(code, "x = x.reshape(x.size(0), *[6, 5, 2]).permute(0, 3, 1, 2)"),
          "rows reshaped to an image: height, width, channel, then channels first for torch");
    Check(Contains(code, "nn.LazyConv2d(out_channels=4, kernel_size=3, stride=1, padding=1, bias=True)"),
          "Conv2D: its filters, kernel, stride and same padding as the Engine resolves it");
    Check(Contains(code, "nn.LazyConv2d(out_channels=4, kernel_size=5, stride=1, padding=0, bias=True)"),
          "Conv2D: valid padding is 0");
    Check(Contains(code, "nn.MaxPool2d(kernel_size=3, stride=1, padding=1)"), "MaxPool2D: its settings");
    Check(Contains(code, "nn.LazyBatchNorm2d("), "BatchNorm after a convolution: 2-D");
    const std::string saved = "        v" + std::to_string(stem) + " = x\n";
    Check(Contains(code, saved), "the stem's output, read twice, is kept");
    Check(Contains(code, "x = v" + std::to_string(pool) + " + v" + std::to_string(stem) + "\n"),
          "Add combines the branch and the skip");
    // Every module is called, in order: 5 of them, layer0 .. layer4.
    bool all_called = true;
    for (int i = 0; i < 5; ++i)
        all_called = all_called && Contains(code, "x = self.layer" + std::to_string(i) + "(x)");
    Check(all_called, "the forward calls every module __init__ made (the convolutions and the pool too)");
}

// The pools as the Engine sizes them, and a model layer the export cannot
// write: refused, naming it (LeNet-5's average pools were left out and the
// export trained another network).
void CheckPoolsAndUnwrittenLayers() {
    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[64]"}});
    const int image = g.Add(gui::NodeType::Reshape, "Image", {{"shape", "8,8,1"}});
    const int conv = g.Add(gui::NodeType::Conv2D, "Conv", {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "same"}});
    const int average = g.Add(gui::NodeType::AvgPool2D, "Average", {{"pool_size", "3"}});
    const int maximum = g.Add(gui::NodeType::MaxPool2D, "Max", {{"pool_size", "3"}, {"padding", "same"}});
    const int global = g.Add(gui::NodeType::GlobalAvgPool, "Global");
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
    for (auto& node : g.nodes)
        if (node.id == average) node.parameters.erase("stride");  // not set: the window
    g.Connect(data, image);
    g.Connect(image, conv);
    g.Connect(conv, average);
    g.Connect(average, maximum);
    g.Connect(maximum, global);
    g.Connect(global, head);
    const std::string code = PyTorchOf(g);
    Check(Contains(code, "nn.AvgPool2d(kernel_size=3, stride=3, padding=0)"),
          "AvgPool2D: written, its stride the window when the node has none");
    Check(Contains(code, "nn.MaxPool2d(kernel_size=3, stride=2, padding=1)"),
          "MaxPool2D: the node's stride, \"same\" padding resolved as the Engine does");
    Check(Contains(code, "nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())"),
          "GlobalAvgPool on a feature map: one value per channel, as rows");
    bool all_called = true;
    for (int i = 0; i < 5; ++i)
        all_called = all_called && Contains(code, "x = self.layer" + std::to_string(i) + "(x)");
    Check(all_called, "the forward calls the convolution, both pools, the global pool and the head");

    Graph sequence;
    const int tokens = sequence.Add(gui::NodeType::DataInput, "Tokens");
    const int embed = sequence.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "6"}});
    const int over_time = sequence.Add(gui::NodeType::GlobalMaxPool, "Over time");
    const int classes = sequence.Add(gui::NodeType::Dense, "Classes", {{"units", "2"}});
    sequence.Connect(tokens, embed);
    sequence.Connect(embed, over_time);
    sequence.Connect(over_time, classes);
    Check(Contains(PyTorchOf(sequence), "x = x.max(dim=1).values  # over time"),
          "GlobalMaxPool on a sequence: the max over time, its gradient to the first maximum (max, not amax)");

    // A feature map reached through an Identity and a Concatenate is still a
    // feature map; a Data Input of [H, W, C] is one; a pool after a Dense is
    // neither, and is refused rather than pooled over the wrong axes.
    Graph merged;
    const int pixels = merged.Add(gui::NodeType::DataInput, "Pixels", {{"shape", "[8, 8, 3]"}});
    const int left = merged.Add(gui::NodeType::Conv2D, "Left", {{"filters", "4"}, {"padding", "same"}});
    const int right = merged.Add(gui::NodeType::Conv2D, "Right", {{"filters", "4"}, {"padding", "same"}});
    const int join = merged.Add(gui::NodeType::Concatenate, "Join");
    const int pass = merged.Add(gui::NodeType::Identity, "Pass");
    const int pooled = merged.Add(gui::NodeType::GlobalAvgPool, "Pooled");
    const int scores = merged.Add(gui::NodeType::Dense, "Scores", {{"units", "2"}});
    merged.Connect(pixels, left);
    merged.Connect(pixels, right);
    merged.Connect(left, join, 0, 0);
    merged.Connect(right, join, 0, 1);
    merged.Connect(join, pass);
    merged.Connect(pass, pooled);
    merged.Connect(pooled, scores);
    const std::string merged_code = PyTorchOf(merged);
    Check(Contains(merged_code, "nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())") &&
              !Contains(merged_code, "x.mean(dim=1)"),
          "GlobalAvgPool after a Concatenate and an Identity of feature maps: a feature-map pool");
    const auto joined = [&](const char* dim) {
        for (auto& node : merged.nodes)
            if (node.id == join) node.parameters["dim"] = dim;
        return PyTorchOf(merged);
    };
    Check(Contains(joined("3"), "], dim=1)") && Contains(joined("-1"), "], dim=1)") && Contains(joined("1"), "], dim=2)"),
          "a Concatenate of pictures: their channels (dim 3) come first in torch, their height (dim 1) after them");

    Graph image_rows;
    const int image_data = image_rows.Add(gui::NodeType::DataInput, "Images", {{"shape", "[8, 8, 3]"}});
    const int image_pool = image_rows.Add(gui::NodeType::GlobalMaxPool, "Pool");
    const int image_head = image_rows.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    image_rows.Connect(image_data, image_pool);
    image_rows.Connect(image_pool, image_head);
    Check(Contains(PyTorchOf(image_rows), "nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten())"),
          "GlobalMaxPool straight after a Data Input of [H, W, C]: a feature-map pool");

    Graph unknown;
    const int features = unknown.Add(gui::NodeType::DataInput, "Features", {{"shape", "[10]"}});
    const int hidden = unknown.Add(gui::NodeType::Dense, "Hidden", {{"units", "6"}});
    const int odd_pool = unknown.Add(gui::NodeType::GlobalAvgPool, "Odd pool");
    const int odd_head = unknown.Add(gui::NodeType::Dense, "Odd head", {{"units", "2"}});
    unknown.Connect(features, hidden);
    unknown.Connect(hidden, odd_pool);
    unknown.Connect(odd_pool, odd_head);
    Check(Contains(PyTorchOf(unknown), "raise ValueError('Odd pool: code export cannot tell whether it pools"),
          "a global pool on neither a feature map nor a sequence is refused, by name");

    Graph adaptive;
    const int grid = adaptive.Add(gui::NodeType::DataInput, "Grid", {{"shape", "[8, 8, 1]"}});
    const int shrink = adaptive.Add(gui::NodeType::AdaptiveAvgPool, "Shrink", {{"output_size", "0"}});
    adaptive.Connect(grid, shrink);
    Check(Contains(PyTorchOf(adaptive), "raise ValueError('Shrink: output_size must be positive"),
          "an Adaptive Avg Pool the Engine cannot size is refused with its reason");

    Graph upsampled;
    const int rows = upsampled.Add(gui::NodeType::DataInput, "Rows", {{"shape", "[16]"}});
    const int map = upsampled.Add(gui::NodeType::Reshape, "Map", {{"shape", "4,4,1"}});
    const int up = upsampled.Add(gui::NodeType::Upsample, "Twice as large");
    const int flat = upsampled.Add(gui::NodeType::Flatten, "Flatten");
    const int out = upsampled.Add(gui::NodeType::Dense, "Out", {{"units", "2"}});
    upsampled.Connect(rows, map);
    upsampled.Connect(map, up);
    upsampled.Connect(up, flat);
    upsampled.Connect(flat, out);
    const std::string refused = PyTorchOf(upsampled);
    Check(Contains(refused, "raise ValueError('Twice as large: code export does not write ") &&
              !Contains(refused, "class GeneratedModel"),
          "a model layer the export has no code for is refused, by name, not left out of the model");
}

// A Split sends each output to its own reader (both read the whole tensor
// before, TOFIX233 A19); TensorFlow and Keras write a straight chain only and
// refuse a graph that branches, naming where (they wrote another network
// before, A17).
// Global Avg / Max Pool over a sequence's steps (TOFIX251 251.10a): mean +
// std unmasked; masked over each row's own steps when the layer reads the
// lengths (padded token rows, counted from the ids; whole audio clips, given
// to forward(self, x, lengths=None)); mean + std on a feature map refused.
void CheckSequencePools() {
    const auto token_graph = [](const std::map<std::string, std::string>& pool, gui::NodeType type, int& pool_id) {
        Graph g;
        const int tokens = g.Add(gui::NodeType::DataInput, "Tokens");
        const int embed = g.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "6"}});
        pool_id = g.Add(type, "Pool", pool);
        const int classes = g.Add(gui::NodeType::Dense, "Classes", {{"units", "2"}});
        g.Connect(tokens, embed);
        g.Connect(embed, pool_id);
        g.Connect(pool_id, classes);
        return g;
    };
    int pool = 0;
    const Graph statistics = token_graph({{"statistics", "mean_std"}}, gui::NodeType::GlobalAvgPool, pool);
    Check(Contains(PyTorchOf(statistics),
                   "x = torch.cat([x.mean(dim=1), torch.sqrt(x.var(dim=1, unbiased=False) + 1e-5)], dim=1)"),
          "mean + std on a sequence: the means, then the population stds with 1e-5 inside the root");
    Graph mean = token_graph({}, gui::NodeType::GlobalAvgPool, pool);
    for (auto& node : mean.nodes)
        if (node.id == pool) node.parameters.erase("statistics");  // a graph saved before the parameter
    Check(Contains(PyTorchOf(mean), "x = x.mean(dim=1)  # over time"), "a Global Avg Pool saved without statistics is the mean");

    cyxwiz::CodeExportOptions tokens;
    tokens.timestamp = false;
    tokens.token_pad_id = 0;
    tokens.packed_layer_nodes = {pool};
    const std::string packed =
        cyxwiz::ExportGraphCode(statistics.nodes, statistics.links, cyxwiz::CodeFramework::PyTorch, tokens).code;
    Check(Contains(packed, "lengths = ((x if x.dim() == 2 else x[..., 0]) != 0).sum(dim=1).clamp(min=1).cpu()") &&
              Contains(packed, "valid = (torch.arange(x.size(1), device=x.device)[None, :] < lengths.to(x.device)[:, None])[..., None]") &&
              Contains(packed, "count = lengths.to(x.device).clamp(1, x.size(1))[:, None].to(x.dtype)") &&
              Contains(packed, "mean = torch.where(valid, x, 0.0).sum(dim=1) / count") &&
              Contains(packed, "x = torch.cat([mean, torch.sqrt(torch.where(valid, x - mean[:, None, :], 0.0).pow(2).sum(dim=1) / count + 1e-5)], dim=1)") &&
              Contains(packed, "    def forward(self, x):"),
          "padded token rows: mean + std over each row's own tokens, the lengths counted from the ids");
    int max_pool = 0;
    const Graph maximum = token_graph({}, gui::NodeType::GlobalMaxPool, max_pool);
    tokens.packed_layer_nodes = {max_pool};
    Check(Contains(cyxwiz::ExportGraphCode(maximum.nodes, maximum.links, cyxwiz::CodeFramework::PyTorch, tokens).code,
                   "x = torch.where(valid, x, float('-inf')).max(dim=1).values"),
          "padded token rows: the max over each row's own tokens, a pad never wins");

    // Whole audio clips: the features reach the model as [batch, frames,
    // bins], and the batch carries each clip's frames.
    Graph audio;
    const int clips = audio.Add(gui::NodeType::DataInput, "Clips", {{"file_category", "audio"}});
    const int mfcc = audio.Add(gui::NodeType::MFCC, "MFCC", {{"n_mfcc", "13"}});
    const int scale = audio.Add(gui::NodeType::Normalize, "Scale", {{"statistics", "per_bin"}});
    const int clip_pool = audio.Add(gui::NodeType::GlobalAvgPool, "Clip pool", {{"statistics", "mean"}});
    const int digits = audio.Add(gui::NodeType::Dense, "Digits", {{"units", "10"}});
    audio.Connect(clips, mfcc);
    audio.Connect(mfcc, scale);
    audio.Connect(scale, clip_pool);
    audio.Connect(clip_pool, digits);
    Check(Contains(PyTorchOf(audio), "x = x.mean(dim=1)  # over time"),
          "a pool after an MFCC and a Normalize pools the frames");
    cyxwiz::CodeExportOptions whole;
    whole.timestamp = false;
    whole.lengths_argument = true;
    whole.packed_layer_nodes = {clip_pool};
    const std::string whole_code = cyxwiz::ExportGraphCode(audio.nodes, audio.links, cyxwiz::CodeFramework::PyTorch, whole).code;
    Check(Contains(whole_code, "    def forward(self, x, lengths=None):") &&
              Contains(whole_code, "lengths = torch.full((x.size(0),), steps, dtype=torch.long) if lengths is None else lengths.cpu()") &&
              Contains(whole_code, "x = torch.where(valid, x, 0.0).sum(dim=1) / count") && !Contains(whole_code, "!= 0).sum"),
          "whole clips: the forward takes each clip's frames (None: every frame is real) and pools its own frames");

    Graph image;
    const int pixels = image.Add(gui::NodeType::DataInput, "Pixels", {{"shape", "[8, 8, 3]"}});
    const int conv = image.Add(gui::NodeType::Conv2D, "Conv", {{"filters", "4"}, {"padding", "same"}});
    const int stats = image.Add(gui::NodeType::GlobalAvgPool, "Stats", {{"statistics", "mean_std"}});
    const int head = image.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    image.Connect(pixels, conv);
    image.Connect(conv, stats);
    image.Connect(stats, head);
    const std::string image_code = PyTorchOf(image);
    Check(Contains(image_code, "raise ValueError('Stats: mean + std statistics pool a sequence over time, not a feature map") &&
              !Contains(image_code, "AdaptiveAvgPool2d(1)"),
          "mean + std on a feature map is refused, by name, not written as a mean");
}

// The Conv1D section (TOFIX251 251.10b): PyTorch writes it as the Engine
// trains it - [batch, channels, steps] in, LazyConv1d with dilation and
// groups, MaxPool1d / AvgPool1d, the close over the steps - and, when the
// layers read the lengths, each window over each row's own steps. TensorFlow,
// Keras and PyCyxWiz refuse it by name. Fail-first: the export refused every
// Conv1D, and the other frameworks left it out of the model.
void CheckConv1DSection() {
    Graph text;
    const int tokens = text.Add(gui::NodeType::DataInput, "Tokens");
    const int embed = text.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "6"}});
    const int conv = text.Add(gui::NodeType::Conv1D, "Conv",
                              {{"filters", "8"}, {"kernel_size", "3"}, {"dilation", "2"}, {"groups", "2"}, {"padding", "same"}});
    const int relu = text.Add(gui::NodeType::ReLU, "ReLU");
    const int max = text.Add(gui::NodeType::MaxPool1D, "Max", {{"pool_size", "2"}, {"stride", "2"}});
    const int avg = text.Add(gui::NodeType::AvgPool1D, "Avg", {{"pool_size", "3"}, {"stride", "1"}, {"padding", "1"}});
    const int close = text.Add(gui::NodeType::GlobalAvgPool, "Close", {{"statistics", "mean"}});
    const int classes = text.Add(gui::NodeType::Dense, "Classes", {{"units", "2"}});
    text.Connect(tokens, embed);
    text.Connect(embed, conv);
    text.Connect(conv, relu);
    text.Connect(relu, max);
    text.Connect(max, avg);
    text.Connect(avg, close);
    text.Connect(close, classes);
    const std::string plain = PyTorchOf(text);
    Check(Contains(plain, "nn.LazyConv1d(out_channels=8, kernel_size=3, stride=1, padding=2, dilation=2, groups=2, bias=True)") &&
              Contains(plain, "nn.MaxPool1d(kernel_size=2, stride=2, padding=0)") &&
              Contains(plain, "nn.AvgPool1d(kernel_size=3, stride=1, padding=1)") &&
              Contains(plain, "x = x.transpose(1, 2)  # [batch, channels, steps], as torch's Conv1d reads them") &&
              Contains(plain, "x = x.transpose(1, 2)  # [batch, steps, channels]: pooled over the steps") &&
              Contains(plain, "x = x.mean(dim=1)  # over time") && !Contains(plain, "conv_lengths") &&
              Contains(plain, "class GeneratedModel") && !Contains(plain, "export is blocked"),
          "an Embedding's Conv1D section: transposed in, LazyConv1d with dilation and groups, the 1-D pools, the "
          "mean over the steps");

    cyxwiz::CodeExportOptions padded;
    padded.timestamp = false;
    padded.token_pad_id = 0;
    padded.packed_layer_nodes = {conv, max, avg, close};
    const std::string masked = cyxwiz::ExportGraphCode(text.nodes, text.links, cyxwiz::CodeFramework::PyTorch, padded).code;
    const std::string steps_mask =
        "torch.arange(x.size(2), device=x.device)[None, None, :] >= conv_lengths.to(x.device)[:, None, None]";
    Check(Contains(masked, "conv_lengths = lengths  # each row's own steps") &&
              Contains(masked, "x = x.masked_fill(" + steps_mask + ", 0.0)  # the padding after each row's own steps") &&
              Contains(masked, "x = x.masked_fill(" + steps_mask + ", float('-inf'))  # the padding after each row's own steps") &&
              Contains(masked, "conv_lengths = torch.where(conv_lengths > 0, (torch.div(conv_lengths - 1, 1, rounding_mode='floor') + 1).clamp(min=0), 0)") &&
              Contains(masked, "conv_lengths = torch.where(conv_lengths > 0, (torch.div(conv_lengths - 2, 2, rounding_mode='floor') + 1).clamp(min=0), 0)") &&
              Contains(masked, "valid = (torch.arange(x.size(1), device=x.device)[None, :] < conv_lengths.to(x.device)[:, None])[..., None]") &&
              Contains(masked, "x = torch.where(valid, x, 0.0).sum(dim=1) / count"),
          "padded token rows: each window reads each row's own steps (0, or -inf before a max), the lengths follow "
          "torch's rule (a row with none keeps none), the close pools each row's own steps");

    Graph rows;
    const int data = rows.Add(gui::NodeType::DataInput, "Rows", {{"shape", "[12]"}});
    const int first = rows.Add(gui::NodeType::Conv1D, "Conv", {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "valid"}});
    const int flat = rows.Add(gui::NodeType::Flatten, "Flatten");
    const int out = rows.Add(gui::NodeType::Dense, "Out", {{"units", "1"}});
    rows.Connect(data, first);
    rows.Connect(first, flat);
    rows.Connect(flat, out);
    const std::string row_code = PyTorchOf(rows);
    Check(Contains(row_code, "x = x.reshape(x.size(0), 1, -1)  # the rows are channel-major: [batch, channels, steps]") &&
              Contains(row_code, "nn.LazyConv1d(out_channels=4, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, bias=True)") &&
              Contains(row_code, "x = torch.flatten(x, 1)"),
          "table rows: one channel of steps, a Conv1D saved before dilation and groups writes 1 and 1, Flatten as the "
          "Engine's order");

    // A Batch Norm inside the section (TOFIX251 251.10d): BatchNorm1d on
    // [batch, channels, steps]; with the lengths, over the batch's real steps
    // only, gathered and put back, 0 after them. Fail-first: the section
    // refused a Batch Norm by name, and the export with it.
    Graph normed;
    const int ids = normed.Add(gui::NodeType::DataInput, "Tokens");
    const int vectors = normed.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "6"}});
    const int filters = normed.Add(gui::NodeType::Conv1D, "Conv", {{"filters", "4"}, {"kernel_size", "3"}});
    const int norm = normed.Add(gui::NodeType::BatchNorm, "Norm");
    const int pooled = normed.Add(gui::NodeType::GlobalAvgPool, "Close");
    const int scores = normed.Add(gui::NodeType::Dense, "Scores", {{"units", "2"}});
    normed.Connect(ids, vectors);
    normed.Connect(vectors, filters);
    normed.Connect(filters, norm);
    normed.Connect(norm, pooled);
    normed.Connect(pooled, scores);
    const std::string norm_plain = PyTorchOf(normed);
    Check(Contains(norm_plain, "nn.LazyBatchNorm1d(eps=") && Contains(norm_plain, "x = self.layer2(x)") &&
              !Contains(norm_plain, "index_put") && !Contains(norm_plain, "export is blocked"),
          "a Batch Norm inside the section: BatchNorm1d on [batch, channels, steps]");
    cyxwiz::CodeExportOptions norm_padded;
    norm_padded.timestamp = false;
    norm_padded.token_pad_id = 0;
    norm_padded.packed_layer_nodes = {filters, norm, pooled};
    const std::string norm_masked =
        cyxwiz::ExportGraphCode(normed.nodes, normed.links, cyxwiz::CodeFramework::PyTorch, norm_padded).code;
    Check(Contains(norm_masked, "valid = torch.arange(x.size(2), device=x.device)[None, :] < conv_lengths.to(x.device)[:, None]  # each row's own steps") &&
              Contains(norm_masked, "by_step = x.transpose(1, 2)  # [batch, steps, channels]") &&
              Contains(norm_masked, "x = by_step.new_zeros(by_step.shape).index_put((valid,), self.layer2(by_step[valid])).transpose(1, 2)") &&
              !Contains(norm_masked, "x = self.layer2(x)"),
          "padded token rows: the section's Batch Norm normalises over the real steps only and leaves 0 after them");

    for (const auto framework : {cyxwiz::CodeFramework::TensorFlow, cyxwiz::CodeFramework::Keras,
                                 cyxwiz::CodeFramework::PyCyxWiz}) {
        const std::string code = cyxwiz::ExportGraphCode(rows.nodes, rows.links, framework).code;
        Check(Contains(code, "Conv: code export writes Conv1D and Max / Avg Pool 1D for PyTorch only yet") &&
                  !Contains(code, "class GeneratedModel"),
              "another framework refuses the Conv1D section by name instead of leaving it out");
    }
}

void CheckSplitAndChainOnlyExports() {
    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[8]"}});
    const int shared = g.Add(gui::NodeType::Dense, "Shared", {{"units", "16"}});
    const int cut = g.Add(gui::NodeType::Split, "Cut", {{"split_size", "6"}, {"dim", "1"}});
    const int a = g.Add(gui::NodeType::Dense, "Head A", {{"units", "8"}});
    const int b = g.Add(gui::NodeType::Dense, "Head B", {{"units", "8"}});
    const int join = g.Add(gui::NodeType::Concatenate, "Join", {{"dim", "1"}});
    const int classes = g.Add(gui::NodeType::Dense, "Classes", {{"units", "4"}});
    g.Connect(data, shared);
    g.Connect(shared, cut);
    g.Connect(cut, a, 0, 0);
    g.Connect(cut, b, 1, 0);
    g.Connect(a, join, 0, 0);
    g.Connect(b, join, 0, 1);
    g.Connect(join, classes);
    const std::string code = PyTorchOf(g);
    const std::string v = "v" + std::to_string(cut);
    Check(Contains(code, "        " + v + "_0, " + v + "_1 = torch.split(x, [6, x.size(1) - 6], dim=1)\n"),
          "Split: torch.split with the node's split_size and dim");
    Check(Contains(code, "        x = " + v + "_0\n        x = self.layer1(x)\n"), "head A reads Output 1");
    Check(Contains(code, "        x = " + v + "_1\n        x = self.layer2(x)\n"), "head B reads Output 2");
    Check(!Contains(code, "        " + v + " = x"), "the Split is not kept whole");
    Check(Contains(code, "x = torch.cat([v" + std::to_string(a) + ", v" + std::to_string(b) + "], dim=1)") ||
              Contains(code, "x = torch.cat([v" + std::to_string(a) + ", x], dim=1)"),
          "the heads are concatenated");

    // A Split read straight by a merge: its parts
    Graph halves;
    const int in = halves.Add(gui::NodeType::DataInput, "Data", {{"shape", "[10]"}});
    const int halve = halves.Add(gui::NodeType::Split, "Halve", {{"split_size", "5"}, {"dim", "-1"}});
    const int sum = halves.Add(gui::NodeType::Add, "Sum");
    const int out = halves.Add(gui::NodeType::Dense, "Out", {{"units", "2"}});
    halves.Connect(in, halve);
    halves.Connect(halve, sum, 0, 0);
    halves.Connect(halve, sum, 1, 1);
    halves.Connect(sum, out);
    const std::string halves_code = PyTorchOf(halves);
    const std::string h = "v" + std::to_string(halve);
    Check(Contains(halves_code, "torch.split(x, [5, x.size(-1) - 5], dim=-1)") &&
              Contains(halves_code, "x = " + h + "_0 + " + h + "_1\n"),
          "a merge reads the Split's two parts");

    // A Split of a Split: the inner one reads its part
    Graph twice;
    const int t_in = twice.Add(gui::NodeType::DataInput, "Data", {{"shape", "[9]"}});
    const int outer = twice.Add(gui::NodeType::Split, "Outer", {{"split_size", "3"}, {"dim", "1"}});
    const int inner = twice.Add(gui::NodeType::Split, "Inner", {{"split_size", "2"}, {"dim", "1"}});
    const int t_head = twice.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    twice.Connect(t_in, outer);
    twice.Connect(outer, inner, 1, 0);
    twice.Connect(inner, t_head, 0, 0);
    const std::string twice_code = PyTorchOf(twice);
    const std::string o = "v" + std::to_string(outer), i = "v" + std::to_string(inner);
    Check(Contains(twice_code, "        x = " + o + "_1\n        " + i + "_0, " + i + "_1 = torch.split(x, [2,"),
          "a Split of a Split's Output 2 splits that part");

    // A Split read by the loss: the forward returns that part, not its input
    Graph tail;
    const int l_in = tail.Add(gui::NodeType::DataInput, "Data", {{"shape", "[6]"}});
    const int l_dense = tail.Add(gui::NodeType::Dense, "Wide", {{"units", "10"}});
    const int l_cut = tail.Add(gui::NodeType::Split, "Logits", {{"split_size", "4"}, {"dim", "1"}});
    const int l_loss = tail.Add(gui::NodeType::CrossEntropyLoss, "Loss");
    tail.Connect(l_in, l_dense);
    tail.Connect(l_dense, l_cut);
    tail.Connect(l_cut, l_loss, 0, 0);
    Check(Contains(PyTorchOf(tail), "        x = v" + std::to_string(l_cut) + "_0\n        return x\n"),
          "a Split the loss reads: the forward returns its Output 1");

    // What the compiler refuses is refused here too, by name
    const auto split_refused = [](std::map<std::string, std::string> params, const std::string& shape,
                                  const std::string& why) {
        Graph r;
        const int in = r.Add(gui::NodeType::DataInput, "Data", {{"shape", shape}});
        const int cut = r.Add(gui::NodeType::Split, "Cut", std::move(params));
        const int head = r.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
        r.Connect(in, cut);
        r.Connect(cut, head, 0, 0);
        return Contains(PyTorchOf(r), "Cut: " + why);
    };
    Check(split_refused({{"split_size", "2"}, {"dim", "0"}}, "[6]", "Split dim 0 is the batch"),
          "a Split of the batch is refused, as the compiler refuses it");
    Check(split_refused({{"split_size", "0"}, {"dim", "1"}}, "[6]", "Split split_size must be at least 1"),
          "a Split of no entries is refused");
    // Image data: torch holds channels first, so a Split's parts would differ
    Graph cnn;
    const int pixels = cnn.Add(gui::NodeType::DataInput, "Pixels", {{"shape", "[8, 8, 3]"}});
    const int conv = cnn.Add(gui::NodeType::Conv2D, "Conv", {{"filters", "4"}, {"padding", "same"}});
    const int flat = cnn.Add(gui::NodeType::Flatten, "Flatten");
    const int f_cut = cnn.Add(gui::NodeType::Split, "Cut", {{"split_size", "10"}, {"dim", "1"}});
    const int f_head = cnn.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    cnn.Connect(pixels, conv);
    cnn.Connect(conv, flat);
    cnn.Connect(flat, f_cut);
    cnn.Connect(f_cut, f_head, 0, 0);
    Check(Contains(PyTorchOf(cnn), "Cut: code export cannot write a Split of image data yet"),
          "a Split of a flattened feature map is refused");
    // A graph the branch walk does not take: a Split there is refused
    Graph inputs;
    const int i_one = inputs.Add(gui::NodeType::DataInput, "One", {{"shape", "[4]"}});
    const int i_other = inputs.Add(gui::NodeType::DataInput, "Other", {{"shape", "[4]"}});
    const int i_sum = inputs.Add(gui::NodeType::Add, "Sum");
    const int i_cut = inputs.Add(gui::NodeType::Split, "Cut", {{"split_size", "2"}, {"dim", "1"}});
    const int i_head = inputs.Add(gui::NodeType::Dense, "Head", {{"units", "2"}});
    inputs.Connect(i_one, i_sum, 0, 0);
    inputs.Connect(i_other, i_sum, 0, 1);
    inputs.Connect(i_sum, i_cut);
    inputs.Connect(i_cut, i_head, 0, 0);
    Check(Contains(PyTorchOf(inputs), "Cut: code export writes a Split only in a graph with one input"),
          "a Split in a graph with two inputs is refused");

    // TensorFlow and Keras: chains only
    const auto refused = [](const Graph& graph, cyxwiz::CodeFramework framework, const std::string& node) {
        const std::string text = cyxwiz::ExportGraphCode(graph.nodes, graph.links, framework).code;
        return Contains(text, node + ": code export writes ") && Contains(text, " only as a straight chain of layers");
    };
    for (const auto framework : {cyxwiz::CodeFramework::TensorFlow, cyxwiz::CodeFramework::Keras}) {
        const std::string name = framework == cyxwiz::CodeFramework::TensorFlow ? "TensorFlow" : "Keras";
        Check(refused(g, framework, "Cut"), name + ": a Split is refused by name");
        // A residual: the first place it branches is the layer both paths read
        Graph residual;
        const int x = residual.Add(gui::NodeType::DataInput, "Data", {{"shape", "[4]"}});
        const int stem = residual.Add(gui::NodeType::Dense, "Stem", {{"units", "4"}});
        const int deep = residual.Add(gui::NodeType::Dense, "Deep", {{"units", "4"}});
        const int skip = residual.Add(gui::NodeType::Add, "Skip");
        const int top = residual.Add(gui::NodeType::Dense, "Top", {{"units", "2"}});
        residual.Connect(x, stem);
        residual.Connect(stem, deep);
        residual.Connect(deep, skip, 0, 0);
        residual.Connect(stem, skip, 0, 1);
        residual.Connect(skip, top);
        Check(refused(residual, framework, "Stem"), name + ": a residual is refused where it branches");
        // Two inputs merged: the merge is the first place it branches
        Graph two;
        const int one = two.Add(gui::NodeType::DataInput, "One", {{"shape", "[4]"}});
        const int other = two.Add(gui::NodeType::DataInput, "Other", {{"shape", "[4]"}});
        const int both = two.Add(gui::NodeType::Add, "Both");
        const int last = two.Add(gui::NodeType::Dense, "Last", {{"units", "2"}});
        two.Connect(one, both, 0, 0);
        two.Connect(other, both, 0, 1);
        two.Connect(both, last);
        Check(refused(two, framework, "Both"), name + ": a merge is refused by name");
        // Two inputs into a two-input op that is not a merge
        Graph dot;
        const int d_a = dot.Add(gui::NodeType::DataInput, "A", {{"shape", "[4]"}});
        const int d_b = dot.Add(gui::NodeType::DataInput, "B", {{"shape", "[4]"}});
        const int d_dot = dot.Add(gui::NodeType::TensorDot, "Dot");
        const int d_out = dot.Add(gui::NodeType::Dense, "Out", {{"units", "2"}});
        dot.Connect(d_a, d_dot, 0, 0);
        dot.Connect(d_b, d_dot, 0, 1);
        dot.Connect(d_dot, d_out);
        Check(refused(dot, framework, "Dot") &&
                  Contains(cyxwiz::ExportGraphCode(dot.nodes, dot.links, framework).code, "it reads two tensors"),
              name + ": a two-input op is refused by name");
        // A Plot on the data reads it, but the model is still a chain
        Graph watched = Mlp();
        const int plot = watched.Add(gui::NodeType::Plot, "Look");
        watched.Connect(watched.nodes.front().id, plot);
        Check(!Contains(cyxwiz::ExportGraphCode(watched.nodes, watched.links, framework).code, "only as a straight chain"),
              name + ": a Plot reading the data does not make the chain a branch");
        // A layer off the chain that leads nowhere would still be written into it
        Graph dead_end = Mlp();
        const int side = dead_end.Add(gui::NodeType::Dense, "Side", {{"units", "5"}});
        dead_end.Connect(dead_end.nodes[1].id, side);
        Check(refused(dead_end, framework, "Hidden"), name + ": a layer branching off the chain is refused");
        Graph fan;
        const int f_in = fan.Add(gui::NodeType::DataInput, "Data", {{"shape", "[4]"}});
        const int trunk = fan.Add(gui::NodeType::Dense, "Trunk", {{"units", "4"}});
        const int left = fan.Add(gui::NodeType::Dense, "Left", {{"units", "2"}});
        const int right = fan.Add(gui::NodeType::Dense, "Right", {{"units", "2"}});
        fan.Connect(f_in, trunk);
        fan.Connect(trunk, left);
        fan.Connect(trunk, right);
        Check(refused(fan, framework, "Trunk"), name + ": a layer two layers read is refused by name");
        const Graph chain = Mlp();
        Check(!Contains(cyxwiz::ExportGraphCode(chain.nodes, chain.links, framework).code, "only as a straight chain"),
              name + ": a straight chain is still written");
    }
}

// The activation the loss applies itself (TOFIX242 2.7b, G1): the Engine
// leaves the last Softmax before Cross Entropy (and the last Sigmoid before
// BCE with Logits) out of the trained model, and every export leaves it out
// too, so the script trains the Engine's model (it trained a double softmax).
Graph WithLastActivation(gui::NodeType activation, gui::NodeType loss_type, const std::string& units, bool branched,
                         bool output_node = false) {
    Graph g;
    const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[8]"}});
    int last = g.Add(gui::NodeType::Dense, "Hidden", {{"units", "16"}});
    g.Connect(data, last);
    if (branched) {
        const int side = g.Add(gui::NodeType::Dense, "Side", {{"units", "16"}});
        const int add = g.Add(gui::NodeType::Add, "Sum");
        g.Connect(data, side);
        g.Connect(last, add, 0, 0);
        g.Connect(side, add, 0, 1);
        last = add;
    }
    const int head = g.Add(gui::NodeType::Dense, "Head", {{"units", units}});
    const int act = g.Add(activation, "Last activation");
    const int loss = g.Add(loss_type, "Loss");
    const int opt = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(last, head);
    g.Connect(head, act);
    g.Connect(act, loss);
    g.Connect(loss, opt);
    if (output_node) {
        // As the committed graphs place it: after the optimizer, a marker.
        const int out = g.Add(gui::NodeType::Output, "Output");
        g.Connect(opt, out);
    }
    return g;
}

void CheckFocalExport(bool dump) {
    using T = gui::NodeType;
    using cyxwiz::CodeFramework;
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    std::string error;
    const auto generate = [&](const Graph& graph, CodeFramework framework = CodeFramework::PyTorch) {
        return cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, framework, error, options);
    };

    auto graph = WithLastActivation(T::Softmax, T::FocalLoss, "3", false);
    auto& focal = graph.nodes.at(4);
    focal.parameters = {{"alpha", " 0.375 "}, {"gamma", "0.5"}, {"reduction", " SUM "}};
    const auto script = generate(graph);
    if (dump) std::cout << "BEGIN focal\n" << script << "\nEND focal\n" << std::flush;
    Check(error.empty() && Contains(script, "class FocalLoss(nn.Module):") &&
              Contains(script, "criterion = FocalLoss(alpha=0.375, gamma=0.5, reduction='sum')") &&
              Contains(script, "loss = criterion(output, target)") && !Contains(script, "criterion = None") &&
              !Contains(script, "F.softmax(") && !Contains(script, "nn.Softmax("),
          "PyTorch Focal Loss uses configured logits, alpha, gamma and sum reduction: " + error);
    Check(Contains(script, "target.dtype not in (torch.int32, torch.int64)") &&
              Contains(script, "target.shape != output.shape[:-1]") && Contains(script, "if invalid.any()"),
          "Focal Loss validates class IDs and axis order before gathering");

    Graph token;
    const int source = token.Add(T::DataInput, "Data", {{"shape", "[6,3]"}});
    const int recurrent = token.Add(T::LSTM, "Recurrent", {{"input_size", "3"}, {"hidden_size", "5"},
                                                           {"return_sequences", "true"}});
    const int scores = token.Add(T::TimeDistributed, "Tags", {{"units", "4"}});
    const int loss = token.Add(T::FocalLoss, "Focal");
    const int optimizer = token.Add(T::Adam, "Adam");
    token.Connect(source, recurrent);
    token.Connect(recurrent, scores);
    token.Connect(scores, loss);
    token.Connect(loss, optimizer);
    const auto sequence = generate(token);
    if (dump) std::cout << "BEGIN focal_token\n" << sequence << "\nEND focal_token\n" << std::flush;
    Check(error.empty() && Contains(sequence, "criterion = FocalLoss(alpha=0.25, gamma=2, reduction='mean')") &&
              Contains(sequence, "loss = criterion(output, target)") && !Contains(sequence, "target.flatten()"),
          "TimeDistributed Focal Loss keeps [batch, steps, classes] and [batch, steps] aligned: " + error);
    focal.parameters.clear();
    Check(Contains(generate(graph), "criterion = FocalLoss(alpha=0.25, gamma=2, reduction='mean')"),
          "Focal Loss retains defaults for older graphs");
    focal.parameters = {{"alpha", "0"}, {"gamma", "0"}};
    Check(Contains(generate(graph), "criterion = FocalLoss(alpha=0, gamma=0, reduction='mean')"),
          "Focal Loss preserves explicit zeros");
    for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
             {"alpha", "-1"}, {"alpha", "0.5junk"}, {"gamma", "nan"}, {"gamma", "1e-80"},
             {"reduction", "none"}, {"reduction", "unknown"}}) {
        focal.parameters = {{key, value}};
        Check(generate(graph).empty() && Contains(error, key),
              "PyTorch rejects invalid Focal Loss training setting " + key + "=" + value);
    }
    focal.parameters.clear();
    for (const auto framework : {CodeFramework::TensorFlow, CodeFramework::Keras, CodeFramework::PyCyxWiz}) {
        Check(generate(graph, framework).empty() && Contains(error, "Focal Loss"),
              "unsupported exports identify Focal Loss instead of substituting cross entropy");
    }
    Check(!Contains(generate(Mlp()), "class FocalLoss("), "graphs without Focal Loss omit its helper");
}

// The exported graph's own call site decides whether to pass a padding
// mask. verify_exported_attention_masks.py runs these exact models.
void CheckAttentionMasks(bool dump) {
    Graph graph;
    const int data = graph.Add(gui::NodeType::DataInput, "Steps", {{"shape", "[5, 16]"}});
    const int attention = graph.Add(gui::NodeType::MultiHeadAttention, "Attention",
                                    {{"embed_dim", "16"}, {"num_heads", "4"}, {"dropout", "0.0"}});
    graph.Connect(data, attention);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.lengths_argument = true;
    options.packed_layer_nodes = {attention};
    auto& params = graph.nodes.back().parameters;
    const auto export_model = [&] {
        return cyxwiz::ExportGraphCode(graph.nodes, graph.links, cyxwiz::CodeFramework::PyTorch, options).code;
    };
    Graph transformed;
    const int tokens = transformed.Add(gui::NodeType::DataInput, "Tokens", {{"shape", "[13]"}});
    const int embedding = transformed.Add(gui::NodeType::Embedding, "Embedding",
                                          {{"num_embeddings", "20"}, {"embedding_dim", "16"}});
    const int conv = transformed.Add(gui::NodeType::Conv1D, "Conv",
                                     {{"filters", "16"}, {"kernel_size", "5"}, {"stride", "2"}, {"padding", "valid"}});
    const int reader = transformed.Add(gui::NodeType::MultiHeadAttention, "Reader");
    transformed.Connect(tokens, embedding);
    transformed.Connect(embedding, conv);
    transformed.Connect(conv, reader);
    cyxwiz::CodeExportOptions text;
    text.timestamp = false;
    text.token_pad_id = 0;
    text.packed_layer_nodes = {conv, reader};

    for (const int kv : {0, 4, 2, 1}) {
        params["use_bias"] = kv == 1 ? "false" : "true";
        for (const int mode : {0, 1, 2}) {
            params["causal"] = mode ? "true" : "false";
            const bool leading_zeroes = kv == 2 && mode == 2;
            params["embed_dim"] = leading_zeroes ? "016" : "16";
            params["num_heads"] = leading_zeroes ? "04" : "4";
            params["num_kv_heads"] = leading_zeroes ? "02" : std::to_string(kv);
            params["sliding_window"] = mode == 2 ? (leading_zeroes ? "02" : "2") : "0";
            const std::string name = "attention_" + std::to_string(kv) + "_" + std::to_string(mode);
            const std::string code = export_model();
            if (leading_zeroes)
                Check(Contains(code, "ConfigurableAttention(16, 4,") && Contains(code, "num_kv_heads=2,") &&
                          Contains(code, "sliding_window=2,"),
                      "validated decimal dimensions and window are valid Python literals");
            if (mode == 2) {
                Check(Contains(code, "sliding_window=2") && Contains(code, "x, _ = self.layer0(x, x, x)") &&
                          !Contains(code, "key_padding = ") && !Contains(code, "def attend_steps"),
                      name + " uses its causal window alone, including on padded queries");
            } else {
                Check(Contains(code, "key_padding = torch.arange(steps") &&
                          Contains(code, "x = attend_steps(self.layer0, x, key_padding)") &&
                          Contains(code, "none = hidden.all(dim=1)"),
                      name + " supports empty rows as well as partial padding");
            }
            if (dump) std::cout << "BEGIN " << name << "\n" << code << "\nEND " << name << "\n" << std::flush;
            transformed.nodes.back().parameters = params;
            const auto after = cyxwiz::ExportGraphCode(transformed.nodes, transformed.links,
                                                        cyxwiz::CodeFramework::PyTorch, text).code;
            Check(Contains(after, "steps_after(lengths, -3, 2, 5)") &&
                      Contains(after, mode == 2 ? "x, _ = self.layer2(x, x, x)" : "x = attend_steps(self.layer2, x, "),
                  name + " applies the same attention policy after a stride-two convolution");
            if (dump)
                std::cout << "BEGIN conv_" << name << "\n" << after << "\nEND conv_" << name << "\n" << std::flush;
        }
    }
    params["causal"] = "false";
    Check(Contains(export_model(), "sliding_window need causal=true"), "noncausal windows cannot ignore pad keys");
    params["causal"] = "true";
    params["sliding_window"] = "2bad";
    Check(Contains(export_model(), "sliding_window must be a non-negative integer"),
          "a partial window value cannot switch the graph to unmasked attention");
    params["sliding_window"] = "0";
    params["num_kv_heads"] = "3";
    Check(Contains(export_model(), "num_kv_heads must divide num_heads"),
          "incompatible grouped heads fail at export");
}

// Conv1D and the 1-D pools on sequence paths (TOFIX251 251.20a): the steps stay
// batch-first and each reader works out its rows' own steps from the tokens'
// lengths by its own branch's rule, with a row that has none handled. The
// numbers are test_oracle_train's.
void CheckConv1DOnPaths() {
    const auto conv = [](Graph& g, const std::string& name, const char* kernel, const char* stride, const char* padding) {
        return g.Add(gui::NodeType::Conv1D, name,
                     {{"filters", "8"}, {"kernel_size", kernel}, {"stride", stride}, {"padding", padding}});
    };
    Graph g;
    const int tokens = g.Add(gui::NodeType::DataInput, "Tokens", {{"shape", "[12]"}});
    const int embed = g.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "6"}});
    const int half = conv(g, "Half", "5", "2", "valid");
    const int lstm = g.Add(gui::NodeType::LSTM, "Reader", {{"hidden_size", "4"}});
    const int encoder = g.Add(gui::NodeType::TransformerEncoder, "Encoder", {{"d_model", "8"}, {"num_heads", "2"}});
    const int attention = g.Add(gui::NodeType::MultiHeadAttention, "Attention", {{"embed_dim", "8"}, {"num_heads", "2"}});
    const int pool = g.Add(gui::NodeType::GlobalMaxPool, "Pool");
    const int four = conv(g, "Four", "4", "1", "valid");
    const int norm = g.Add(gui::NodeType::BatchNorm, "Norm");
    const int flat = g.Add(gui::NodeType::Flatten, "Flat");
    const int joined = g.Add(gui::NodeType::Concatenate, "Joined", {{"dim", "1"}});
    const int all = g.Add(gui::NodeType::Concatenate, "All", {{"dim", "1"}});
    const int out = g.Add(gui::NodeType::Dense, "Out", {{"units", "2"}});
    g.Connect(tokens, embed);
    g.Connect(embed, half);
    g.Connect(half, lstm);
    g.Connect(half, encoder);
    g.Connect(encoder, attention);
    g.Connect(attention, pool);
    g.Connect(embed, four);
    g.Connect(four, norm);
    g.Connect(norm, flat);
    g.Connect(lstm, joined);
    g.Connect(pool, joined, 0, 1);
    g.Connect(joined, all);
    g.Connect(flat, all, 0, 1);
    g.Connect(all, out);
    Check(Contains(PyTorchOf(g), "cannot follow the steps it reads; give the graph a loss"),
          "without a loss the graph has no plan to read the steps from, and the export says so");
    g.Connect(out, g.Add(gui::NodeType::CrossEntropyLoss, "Loss"));
    const std::string plain = PyTorchOf(g);
    Check(Contains(plain, "(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]") &&
              Contains(plain, "nn.LSTM(input_size=8") &&
              Contains(plain, "x = torch.flatten(x.transpose(1, 2), 1)  # one channel's steps after another's") &&
              !Contains(plain, "def steps_after") && !Contains(plain, "def past_steps") &&
              !Contains(plain, "export is blocked"),
          "a graph that branches with every step real: the windows over the steps, no masks and no helpers");

    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.token_pad_id = 0;
    options.packed_layer_nodes = {half, lstm, encoder, attention, pool, four, norm, flat};
    const std::string code = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    const std::string halved = "steps_after(lengths, -3, 2, 5)", fours = "steps_after(lengths, -3, 1, 4)";
    Check(Contains(code, "def steps_after(lengths, add, stride, shortest):") &&
              Contains(code, "x = x.masked_fill(past_steps(x, lengths)[..., None], 0.0)") &&
              Contains(code, "x = x.masked_fill(past_steps(x, " + halved + ")[..., None], 0.0)") &&
              Contains(code, "x = x.masked_fill(past_steps(x, " + fours + ")[..., None], 0.0)") &&
              !Contains(code, "conv_lengths"),
          "padded rows: each branch's steps from the rows' lengths by its own windows, not from the branch beside it");
    Check(Contains(code, "own = " + halved) && Contains(code, "pack_padded_sequence(x, own.clamp(min=1)") &&
              Contains(code, "x = torch.where(own.to(x.device)[:, None] > 0, x, 0.0)"),
          "the LSTM packs a row with no step as one step and gives 0 for it");
    Check(Contains(code, "x = encode_steps(self.layer") && Contains(code, "x = attend_steps(self.layer") &&
              Contains(code, "none = hidden.all(dim=1)") && !Contains(code, "key_padding = "),
          "the attention layers hide the steps after the windows, a row with none apart");
    for (auto& node : g.nodes) {
        if (node.id != attention) continue;
        node.parameters["causal"] = "true";
        node.parameters["sliding_window"] = "2";
    }
    const auto windowed = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    Check(Contains(windowed, "x = encode_steps(self.layer") && Contains(windowed, "(x, x, x)  # self-attention") &&
              !Contains(windowed, "x = attend_steps(self.layer"),
          "after a convolution, only the windowed attention omits the padding mask");
    Check(Contains(code, "real = ~past_steps(x, " + fours + ")") && Contains(code, "index_put((real,), self.layer"),
          "Batch Norm over the branch's own real steps");

    // Kernel 3, stride 2, padding 1 beside a pool of 2, stride 2: one count of
    // steps for rows of 8, another for a shorter row.
    Graph merge;
    const int ids = merge.Add(gui::NodeType::DataInput, "Tokens", {{"shape", "[8]"}});
    const int vectors = merge.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "8"}});
    const int strided = conv(merge, "Strided", "3", "2", "1");
    const int halves = merge.Add(gui::NodeType::MaxPool1D, "Halves", {{"pool_size", "2"}, {"stride", "2"}});
    const int sum = merge.Add(gui::NodeType::Add, "Sum");
    const int close = merge.Add(gui::NodeType::GlobalAvgPool, "Close");
    merge.Connect(ids, vectors);
    merge.Connect(vectors, strided);
    merge.Connect(vectors, halves);
    merge.Connect(strided, sum);
    merge.Connect(halves, sum, 0, 1);
    merge.Connect(sum, close);
    merge.Connect(close, merge.Add(gui::NodeType::CrossEntropyLoss, "Loss"));
    Check(Contains(PyTorchOf(merge), "class GeneratedModel"), "rows of one length: the two paths meet");
    options.packed_layer_nodes = {strided, halves, close};
    const std::string refused =
        cyxwiz::ExportGraphCode(merge.nodes, merge.links, cyxwiz::CodeFramework::PyTorch, options).code;
    Check(!Contains(refused, "class GeneratedModel") && Contains(refused, "Strided") && Contains(refused, "Halves"),
          "padded rows: the merge is refused, both layers named");
}

void CheckLeftOutActivation() {
    // The model's forward: the last one (helper modules come before the model).
    const auto forward = [](const std::string& code) {
        const size_t at = code.rfind("def forward");
        return at == std::string::npos ? std::string() : code.substr(at, code.find("\n\n", at) - at);
    };
    const Graph ce = WithLastActivation(gui::NodeType::Softmax, gui::NodeType::CrossEntropyLoss, "3", false);
    const std::string torch = cyxwiz::ExportGraphCode(ce.nodes, ce.links, cyxwiz::CodeFramework::PyTorch).code;
    Check(Contains(torch, "nn.CrossEntropyLoss(") && !Contains(forward(torch), "softmax"),
          "PyTorch: no softmax before nn.CrossEntropyLoss (the Engine leaves it out)");
    const std::string tf = cyxwiz::ExportGraphCode(ce.nodes, ce.links, cyxwiz::CodeFramework::TensorFlow).code;
    // TensorFlow and Keras: the cross-entropy then takes raw scores
    // (from_logits=True); before, it took the Softmax's probabilities.
    Check(!Contains(tf, "softmax") && Contains(tf, "SparseCategoricalCrossentropy(from_logits=True)"),
          "TensorFlow: no softmax before the cross-entropy, which takes the raw scores");
    std::string keras = cyxwiz::ExportGraphCode(ce.nodes, ce.links, cyxwiz::CodeFramework::Keras).code;
    std::transform(keras.begin(), keras.end(), keras.begin(), [](unsigned char c) { return std::tolower(c); });
    Check(Contains(keras, "dense(") && !Contains(keras, "softmax") &&
              Contains(keras, "sparsecategoricalcrossentropy(from_logits=true)"),
          "Keras: no softmax before the cross-entropy, which takes the raw scores");
    const std::string cx = cyxwiz::ExportGraphCode(ce.nodes, ce.links, cyxwiz::CodeFramework::PyCyxWiz).code;
    Check(!Contains(cx, "softmax"), "PyCyxWiz: no softmax before the cross-entropy");

    const Graph bce = WithLastActivation(gui::NodeType::Sigmoid, gui::NodeType::BCEWithLogits, "1", false);
    const std::string bce_torch = cyxwiz::ExportGraphCode(bce.nodes, bce.links, cyxwiz::CodeFramework::PyTorch).code;
    Check(Contains(bce_torch, "nn.BCEWithLogitsLoss(") && !Contains(forward(bce_torch), "sigmoid"),
          "PyTorch: no sigmoid before nn.BCEWithLogitsLoss");

    // A Sigmoid before BCE Loss is the model's: it stays.
    const Graph probs = WithLastActivation(gui::NodeType::Sigmoid, gui::NodeType::BCELoss, "1", false);
    const std::string probs_torch = cyxwiz::ExportGraphCode(probs.nodes, probs.links, cyxwiz::CodeFramework::PyTorch).code;
    Check(Contains(forward(probs_torch), "sigmoid"), "PyTorch: a Sigmoid before BCE Loss stays");

    // Branches: the loss reads the head the Softmax read.
    const Graph branched = WithLastActivation(gui::NodeType::Softmax, gui::NodeType::CrossEntropyLoss, "3", true);
    const std::string branched_torch =
        cyxwiz::ExportGraphCode(branched.nodes, branched.links, cyxwiz::CodeFramework::PyTorch).code;
    Check(!Contains(forward(branched_torch), "softmax") && !Contains(branched_torch, "straight chain"),
          "PyTorch with branches: no softmax, the head's scores go to the loss");

    // An Output node is a marker in every export: no layer of its own, so no
    // second softmax and no extra Dense before the cross-entropy that takes
    // raw scores (Keras wrote Dense(10, activation='softmax') for it).
    const Graph with_output =
        WithLastActivation(gui::NodeType::Softmax, gui::NodeType::CrossEntropyLoss, "3", false, true);
    const auto lower = [](std::string text) {
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
        return text;
    };
    const std::string out_keras =
        lower(cyxwiz::ExportGraphCode(with_output.nodes, with_output.links, cyxwiz::CodeFramework::Keras).code);
    Check(!Contains(out_keras, "softmax") && !Contains(out_keras, "dense(10") && Contains(out_keras, "dense(3)") &&
              Contains(out_keras, "sparsecategoricalcrossentropy(from_logits=true)"),
          "Keras with an Output node: no layer for the Output, no softmax, the head's 3 scores to the loss");
    const std::string out_tf =
        lower(cyxwiz::ExportGraphCode(with_output.nodes, with_output.links, cyxwiz::CodeFramework::TensorFlow).code);
    Check(!Contains(out_tf, "softmax") && !Contains(out_tf, "dense(10"),
          "TensorFlow with an Output node: no layer for the Output, no softmax");
    const std::string out_torch =
        cyxwiz::ExportGraphCode(with_output.nodes, with_output.links, cyxwiz::CodeFramework::PyTorch).code;
    Check(Contains(out_torch, "nn.CrossEntropyLoss(") && !Contains(forward(out_torch), "softmax") &&
              !Contains(out_torch, "Linear(10)") && !Contains(out_torch, ", 10, bias"),
          "PyTorch with an Output node: no layer for the Output, no softmax");
    const std::string out_cx =
        lower(cyxwiz::ExportGraphCode(with_output.nodes, with_output.links, cyxwiz::CodeFramework::PyCyxWiz).code);
    Check(!Contains(out_cx, "softmax") && !Contains(out_cx, "out_features=10"),
          "PyCyxWiz with an Output node: no layer for the Output, no softmax");

    // A caller that compiled the graph passes the left-out node; the export
    // then takes it as given and does not compile again (here: none left out,
    // so the Softmax stays).
    cyxwiz::CodeExportOptions compiled;
    compiled.output_activation_left_out_node_id = -1;
    Check(Contains(forward(cyxwiz::ExportGraphCode(ce.nodes, ce.links, cyxwiz::CodeFramework::PyTorch, compiled).code),
                   "softmax"),
          "the export takes the caller's compiled left-out node (-1: the Softmax stays)");
}

// Cyx Transformer Decoder (TOFIX124): with repeat > 1 the PyTorch export
// defines RepeatedDecoderBlock and wraps the block in it; norms_biases_embeddings
// keeps its step embedding out of decay (E7); pycyxwiz gets repeat and
// step_signal. With repeat 1 the export is the plain block, no wrapper class.
void CheckCyxTransformerDecoder() {
    const auto graph = [](const std::string& repeat, const std::string& signal) {
        Graph g;
        const int data = g.Add(gui::NodeType::DataInput, "Data", {{"shape", "[16, 32]"}});
        const int block = g.Add(gui::NodeType::CyxTransformerDecoder, "Looped",
                                {{"d_model", "32"}, {"num_heads", "4"}, {"dim_feedforward", "64"},
                                 {"repeat", repeat}, {"step_signal", signal}});
        const int loss = g.Add(gui::NodeType::CrossEntropyLoss, "Loss");
        const int opt = g.Add(gui::NodeType::AdamW, "AdamW",
                              {{"weight_decay", "0.1"}, {"weight_decay_exclude", "norms_biases_embeddings"}});
        g.Connect(data, block);
        g.Connect(block, loss);
        g.Connect(loss, opt);
        return g;
    };
    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    const Graph looped = graph("3", "step_embedding");
    const auto torch_code = cyxwiz::ExportGraphCode(looped.nodes, looped.links, cyxwiz::CodeFramework::PyTorch, plain).code;
    Check(Contains(torch_code, "class RepeatedDecoderBlock(nn.Module):"), "Cyx decoder: RepeatedDecoderBlock is defined");
    Check(Contains(torch_code, "RepeatedDecoderBlock(CausalTransformerDecoderBlock(d_model=32") &&
              Contains(torch_code, "repeat=3, step_signal='step_embedding', d_model=32)"),
          "Cyx decoder: the block is wrapped with its repeat and step signal");
    Check(Contains(torch_code, "embedding_ids |= {id(m.step_embedding)"),
          "Cyx decoder: norms_biases_embeddings keeps the step embedding out of decay");
    const auto py_code = cyxwiz::ExportGraphCode(looped.nodes, looped.links, cyxwiz::CodeFramework::PyCyxWiz, plain).code;
    Check(Contains(py_code, "repeat=3, step_signal='step_embedding')"), "Cyx decoder: pycyxwiz gets repeat and step_signal");

    const Graph once = graph("1", "none");
    const auto once_code = cyxwiz::ExportGraphCode(once.nodes, once.links, cyxwiz::CodeFramework::PyTorch, plain).code;
    Check(!Contains(once_code, "RepeatedDecoderBlock") && Contains(once_code, "CausalTransformerDecoderBlock(d_model=32"),
          "Cyx decoder: repeat 1 exports the plain block and no wrapper class");
    Check(!Contains(cyxwiz::ExportGraphCode(once.nodes, once.links, cyxwiz::CodeFramework::PyCyxWiz, plain).code,
                    "repeat="),
          "Cyx decoder: repeat 1 gives pycyxwiz no repeat argument");
}

// A graph on the named pins of a table of recordings (TOFIX251 251.13): text
// -> Embedding -> Transformer Encoder -> Global Avg Pool, plus the speaker's
// Embedding (Add); audio -> Mel Spectrogram -> Global Avg Pool; Concatenate ->
// Dense -> Cross Entropy. Without `audio`: text and speaker only.
struct NamedGraph {
    cyxwiz::test::paired_graph::Graph g;
    int text_embedding = -1, encoder = -1, text_pool = -1, speaker_embedding = -1, audio_pool = -1;
};

NamedGraph NamedPinsGraph(bool audio) {
    using T = gui::NodeType;
    NamedGraph n{cyxwiz::test::paired_graph::PairedBase()};
    auto& g = n.g;
    n.text_embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    n.encoder = g.Add(T::TransformerEncoder, "Text encoder",
                      {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"}});
    n.text_pool = g.Add(T::GlobalAvgPool, "Text pool", {{"statistics", "mean"}});
    n.speaker_embedding = g.Add(T::Embedding, "Speaker embedding", {{"num_embeddings", "3"}, {"embedding_dim", "8"}});
    const int with_speaker = g.Add(T::Add, "With speaker");
    const int scores = g.Add(T::Dense, "Scores", {{"units", "3"}});
    g.Field("text", n.text_embedding);
    g.Link(n.text_embedding, n.encoder);
    g.Link(n.encoder, n.text_pool);
    g.Field("speaker", n.speaker_embedding);
    g.Link(n.text_pool, with_speaker, 0, 0);
    g.Link(n.speaker_embedding, with_speaker, 0, 1);
    if (audio) {
        const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "5"}});
        n.audio_pool = g.Add(T::GlobalAvgPool, "Audio pool", {{"statistics", "mean"}});
        const int join = g.Add(T::Concatenate, "Join", {{"dim", "1"}});
        g.Field("audio", mel);
        g.Link(mel, n.audio_pool);
        g.Link(with_speaker, join, 0, 0);
        g.Link(n.audio_pool, join, 0, 1);
        g.Link(join, scores);
    } else {
        g.Link(with_speaker, scores);
    }
    g.Link(scores, g.loss, 0, 0);
    return n;
}

// The parts the model reads, as a compiled run gives them
// (AddSequenceLengthsToExport): the text's lengths counted from its pad id
// reach the encoder and its pool, the audio's (given beside it) its pool.
cyxwiz::CodeExportOptions NamedOptions(NamedGraph& n, bool audio) {
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    auto& g = n.g;
    cyxwiz::ExportNamedInput text{"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {n.encoder, n.text_pool}};
    cyxwiz::ExportNamedInput speaker{"speaker", cyxwiz::kCategoryType, g.PinId(g.loader, "speaker", false), std::nullopt, {}};
    options.named_inputs = {text, speaker};
    if (audio)
        options.named_inputs.push_back({"audio", cyxwiz::kSoundType, g.PinId(g.loader, "audio", false), std::nullopt, {n.audio_pool}});
    return options;
}

std::string ModuleOf(const cyxwiz::GraphCodeExport& out, int node) {
    for (const auto& module : out.modules)
        if (module.node_id == node) return "self." + module.name;
    return "(no module)";
}

// A graph on named pins exports forward(self, text, speaker, ...): one
// argument per part the model reads, in pin order, each read by the node its
// pin feeds; each part's lengths reach only its own readers; the example loop
// unpacks the batch in the same order. TensorFlow, Keras and PyCyxWiz refuse
// it by name. Fail-first: the export wrote forward(self, x) and gave the
// Data Input's one tensor to every pin.
void CheckNamedInputs() {
    // The exported model alone: every export's helper classes before it
    // (PositionalEncoding and others) have a forward(self, x) of their own.
    const auto model_part = [](const std::string& code) {
        const size_t at = code.find("\nclass GeneratedModel(");
        Check(at != std::string::npos, "named pins: the export has its model class");
        return at == std::string::npos ? code : code.substr(at);
    };
    NamedGraph two = NamedPinsGraph(false);
    const auto pair = cyxwiz::ExportGraphCode(two.g.nodes, two.g.links, cyxwiz::CodeFramework::PyTorch,
                                              NamedOptions(two, false));
    Check(Contains(pair.code, "    def forward(self, text, speaker):\n"),
          "named pins: forward(self, text, speaker), one argument per part in pin order");
    Check(Contains(pair.code, "    #     for batch_idx, (text, speaker, target) in enumerate(train_loader):\n") &&
              Contains(pair.code, "    #         output = model(text, speaker)\n"),
          "named pins: the example loop unpacks the batch in pin order and calls model(text, speaker)");
    Check(Contains(pair.code, "        x = text\n        x = " + ModuleOf(pair, two.text_embedding) + "(x)\n") &&
              Contains(pair.code, "        x = speaker\n        x = " + ModuleOf(pair, two.speaker_embedding) + "(x)\n"),
          "named pins: the text's Embedding reads text, the speaker's reads speaker");
    const std::string pair_model = model_part(pair.code);
    Check(!Contains(pair_model, "(self, x") && !Contains(pair_model, "model(data)"),
          "named pins: no one-input forward or loop is left");
    Check(!Contains(pair.code, "v" + std::to_string(two.g.speech) + " = x") &&
              !Contains(pair.code, "v" + std::to_string(two.g.split) + " = x") &&
              !Contains(pair.code, "v" + std::to_string(two.g.loader) + " = x"),
          "named pins: the Data Input, its Data Split and Data Loader write nothing in the forward");

    NamedGraph n = NamedPinsGraph(true);
    const auto out = cyxwiz::ExportGraphCode(n.g.nodes, n.g.links, cyxwiz::CodeFramework::PyTorch, NamedOptions(n, true));
    const std::string& code = out.code;
    Check(Contains(code, "    def forward(self, text, speaker, audio, audio_lengths=None):\n"),
          "named pins: the audio's lengths come after the parts, None by default");
    Check(Contains(code, "        text_lengths = (text != 0).sum(dim=1).clamp(min=1).cpu()\n") &&
              Contains(code, "        text_key_padding = torch.arange(text.size(1), device=text.device)[None, :] >= "
                             "text_lengths.to(text.device)[:, None]  # True: a pad key, no attention\n"),
          "named pins: the text's mask is built from text and its pad id 0");
    Check(Contains(code, "        x = " + ModuleOf(out, n.encoder) + "(x, src_key_padding_mask=text_key_padding)\n"),
          "named pins: the encoder hides the text's pad keys");
    Check(Contains(code, "        audio_lengths = torch.full((audio.size(0),), audio.size(1), dtype=torch.long) if "
                         "audio_lengths is None else audio_lengths.cpu()\n") &&
              !Contains(code, "audio_key_padding") && !Contains(code, "speaker_lengths"),
          "named pins: the audio's lengths are given (None: every frame), the speaker has none");
    const std::string text_pool = "valid = (torch.arange(x.size(1), device=x.device)[None, :] < text_lengths.to(x.device)";
    const std::string audio_pool = "valid = (torch.arange(x.size(1), device=x.device)[None, :] < audio_lengths.to(x.device)";
    Check(Contains(code, text_pool) && Contains(code, audio_pool) && Contains(code, "        x = audio\n"),
          "named pins: the text's pool reads text_lengths; the audio, after its feature node (a data step), is read "
          "as given and its pool reads audio_lengths");
    Check(!Contains(code, " lengths = ") && !Contains(code, "key_padding = torch.arange(steps"),
          "named pins: no one-input lengths are written");
    Check(Contains(code, "    #     for batch_idx, (text, speaker, audio, audio_lengths, target) in enumerate(train_loader):\n") &&
              Contains(code, "    #         output = model(text, speaker, audio, audio_lengths)\n"),
          "named pins: the loop passes the audio's lengths after the parts");

    // The other frameworks refuse it, naming the Data Loader.
    for (const auto& [framework, name] : std::vector<std::pair<cyxwiz::CodeFramework, std::string>>{
             {cyxwiz::CodeFramework::TensorFlow, "TensorFlow"},
             {cyxwiz::CodeFramework::Keras, "Keras"},
             {cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz"}}) {
        const std::string refused = cyxwiz::ExportGraphCode(n.g.nodes, n.g.links, framework, NamedOptions(n, true)).code;
        Check(Contains(refused, "raise ValueError('Loader: code export writes a graph on a Data Loader\\'s named pins "
                                "(text, speaker, audio, durations) for PyTorch only yet"),
              name + ": a graph on named pins is refused by name");
    }

    // Without the parts from the caller, the export compiles the graph to find
    // them: never the one-input form. A Data Loader none of whose pins reach
    // the model is refused by name.
    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    const std::string derived = cyxwiz::ExportGraphCode(n.g.nodes, n.g.links, cyxwiz::CodeFramework::PyTorch, plain).code;
    Check(!derived.empty() && !Contains(model_part(derived), "def forward(self, x"),
          "named pins without the caller's parts: not exported as one input");
    cyxwiz::test::paired_graph::Graph unwired = cyxwiz::test::paired_graph::PairedBase();
    const int lone = unwired.Add(gui::NodeType::Dense, "Lone", {{"units", "3"}});
    unwired.Link(lone, unwired.loss, 0, 0);
    unwired.Field("speaker", unwired.loss, 1);
    const std::string none = cyxwiz::ExportGraphCode(unwired.nodes, unwired.links, cyxwiz::CodeFramework::PyTorch, plain).code;
    Check(Contains(none, "raise ValueError('Loader: code export finds no named pin (text, speaker, audio, durations) "
                         "that the model reads"),
          "named pins none of which reaches the model: refused by name");
}

// A compiled run's parts for the export (AddSequenceLengthsToExport, TOFIX251
// 251.13): one per part bound as an input, in pin order, each with the layers
// that read its own lengths; none of the one-input options. The config is the
// compiler's: the Data Input (1) gives text on pin 12, speaker 13,
// audio 14, durations 15 (unwired); text -> Embedding (2) -> Transformer
// Encoder (3); speaker -> Embedding (4); audio -> LSTM (5).
void CheckNamedInputsFromRun() {
    using T = gui::NodeType;
    cyxwiz::TrainingConfiguration config;
    const auto field = [](const char* name, int pin, cyxwiz::FieldRole role, bool padded, cyxwiz::DataType dtype) {
        cyxwiz::CompiledFieldPin f;
        f.name = name;
        const std::string part = name;
        f.type = part == "text" ? cyxwiz::kTextType : part == "speaker" ? cyxwiz::kCategoryType : part == "audio" ? cyxwiz::kSoundType : cyxwiz::kNumberListType;
        if (f.type == cyxwiz::kTextType) f.pad_id = 0;  // as Compile gives it
        f.pin_id = pin;
        f.role = role;
        f.lengths_padded = padded;
        f.dtype = dtype;
        return f;
    };
    config.fields = {field("text", 12, cyxwiz::FieldRole::Input, true, cyxwiz::DataType::Int64),
                     field("speaker", 13, cyxwiz::FieldRole::Input, false, cyxwiz::DataType::Int64),
                     field("audio", 14, cyxwiz::FieldRole::Input, true, cyxwiz::DataType::Float32),
                     field("durations", 15, cyxwiz::FieldRole::Unwired, true, cyxwiz::DataType::Int32)};
    const auto layer = [](T type, int id, const char* name, std::map<std::string, std::string> params,
                          std::vector<size_t> in, std::vector<size_t> out) {
        cyxwiz::CompiledLayer l;
        l.type = type;
        l.node_id = id;
        l.name = name;
        l.parameters = std::move(params);
        l.input_shape = std::move(in);
        l.output_shape = std::move(out);
        return l;
    };
    config.layers = {
        layer(T::Embedding, 2, "Text embedding", {{"num_embeddings", "10"}, {"embedding_dim", "4"}}, {3}, {3, 4}),
        layer(T::TransformerEncoder, 3, "Text encoder",
              {{"d_model", "4"}, {"num_heads", "2"}, {"dim_feedforward", "8"}, {"dropout", "0"}}, {3, 4}, {3, 4}),
        layer(T::Embedding, 4, "Speaker embedding", {{"num_embeddings", "3"}, {"embedding_dim", "4"}}, {}, {4}),
        layer(T::LSTM, 5, "Audio LSTM", {{"hidden_size", "4"}, {"return_sequences", "true"}}, {6, 4}, {6, 4})};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    const auto node = [](T type, int id) {
        cyxwiz::CompiledGraphNode n;
        n.type = type;
        n.node_id = id;
        return n;
    };
    const auto edge = [](int from, int from_pin, int to, int to_pin) {
        cyxwiz::CompiledGraphEdge e;
        e.from_node_id = from;
        e.from_pin_id = from_pin;
        e.to_node_id = to;
        e.to_pin_id = to_pin;
        return e;
    };
    plan.nodes = {node(T::DataInput, 1), node(T::Embedding, 2), node(T::TransformerEncoder, 3),
                  node(T::Embedding, 4), node(T::LSTM, 5)};
    plan.edges = {edge(1, 12, 2, 21), edge(2, 22, 3, 31), edge(1, 13, 4, 41), edge(1, 14, 5, 51)};
    plan.field_pins = config.fields;

    cyxwiz::CodeExportOptions options;
    options.lengths_argument = true;  // left from another run: cleared
    options.packed_layer_nodes = {9};
    cyxwiz::AddSequenceLengthsToExport(config, options);
    Check(!options.lengths_argument && !options.token_pad_id && options.packed_layer_nodes.empty(),
          "a run on named pins sets none of the one-input lengths options");
    const auto& named = options.named_inputs;
    Check(named.size() == 3 && named[0].name == "text" && named[0].pin_id == 12 && named[1].name == "speaker" &&
              named[1].pin_id == 13 && named[2].name == "audio" && named[2].pin_id == 14,
          "a run on named pins: the parts bound as inputs, in pin order (durations unwired: none)");
    if (named.size() == 3) {
        Check(named[0].pad_id == std::optional<int64_t>(0) && named[0].packed_layer_nodes == std::vector<int>{3},
              "the text's lengths, from its pad id 0, reach its encoder only");
        Check(named[1].packed_layer_nodes.empty() && !named[1].pad_id, "the speaker has no lengths");
        Check(!named[2].pad_id && named[2].packed_layer_nodes == std::vector<int>{5},
              "the audio's lengths, given beside it, reach its LSTM only");
    }
}

// A padded target (TOFIX251 251.14): text -> Embedding -> TimeDistributed 1
// -> MSE Loss, the durations (log(1 + target)) to its Targets. The export
// writes the masked_loss helper once, the criterion with reduction='none',
// and the loop unpacks the durations and their lengths after the text, takes
// log(1 + durations) and calls masked_loss with the node's reduction. A graph
// without one writes none of it. A compiled run names the padded target for
// a loss that reads each row's length only.
void CheckMaskedTarget() {
    using T = gui::NodeType;
    auto g = cyxwiz::test::paired_graph::PairedBase({}, "speech", {}, {}, T::MSELoss);
    g.Node(g.loss).parameters["targets"] = "log1p";
    g.Node(g.loss).parameters["reduction"] = "sum";
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int head = g.Add(T::TimeDistributed, "Durations out", {{"units", "1"}});
    g.Field("text", embedding);
    g.Link(embedding, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("durations", g.loss, 1);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    options.named_inputs = {{"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {}}};
    options.padded_targets = {"durations"};
    const std::string code = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    Check(Contains(code, "def masked_loss(criterion, output, target, lengths, reduction='mean'):\n") &&
              Contains(code, "    mask = (steps[None, :] < lengths.to(target.device)[:, None]).to(output.dtype)\n") &&
              Contains(code, "    per_element = criterion(output, target.view_as(output).to(output.dtype)) * mask\n") &&
              Contains(code, "    return per_element.sum() / (mask.sum() * output[0, 0].numel())\n"),
          "padded target: the masked_loss helper divides by the real elements");
    Check(Contains(code, "    criterion = nn.MSELoss(reduction='none')\n"),
          "padded target: the criterion gives a value per element");
    Check(Contains(code, "    #     for batch_idx, (text, durations, durations_lengths) in enumerate(train_loader):\n"),
          "padded target: the loop unpacks the durations and their lengths after the text");
    Check(Contains(code, "    #         durations = torch.log1p(durations.float())  # Targets: log(1 + target)\n"),
          "padded target: log(1 + durations) before the loss");
    Check(Contains(code, "    #         loss = masked_loss(criterion, output, durations, durations_lengths, 'sum')\n") &&
              !Contains(code, "loss = criterion("),
          "padded target: the loss is masked_loss with the node's reduction");

    NamedGraph plain = NamedPinsGraph(false);
    const std::string unmasked = cyxwiz::ExportGraphCode(plain.g.nodes, plain.g.links, cyxwiz::CodeFramework::PyTorch,
                                                         NamedOptions(plain, false)).code;
    Check(!Contains(unmasked, "masked_loss") && Contains(unmasked, "loss = criterion("),
          "no padded target: no masked_loss");

    cyxwiz::TrainingConfiguration config;
    cyxwiz::CompiledFieldPin text;
    text.name = "text";
    text.type = cyxwiz::kTextType;
    text.pin_id = 12;
    text.role = cyxwiz::FieldRole::Input;
    text.lengths_padded = true;
    cyxwiz::CompiledFieldPin durations;
    durations.name = "durations";
    durations.type = cyxwiz::kNumberListType;
    durations.pin_id = 15;
    durations.role = cyxwiz::FieldRole::Target;
    durations.lengths_padded = true;
    config.fields = {text, durations};
    config.loss_type = T::HuberLoss;
    cyxwiz::CodeExportOptions from_run;
    cyxwiz::AddSequenceLengthsToExport(config, from_run);
    Check(from_run.padded_targets == std::vector<std::string>{"durations"},
          "a run's padded target into Huber Loss is named for the export");
    config.loss_type = T::CrossEntropyLoss;
    cyxwiz::AddSequenceLengthsToExport(config, from_run);
    Check(from_run.padded_targets.empty(), "a loss that reads every position names no padded target");
}

// A feature node the model does not read (TOFIX251 251.14): linked from the
// audio pin with its output unlinked, it gives a run's frames only, and the
// export is the same as without it: not in the forward, not in the loop.
void CheckUnreadFeatureNode() {
    using T = gui::NodeType;
    const auto code_of = [](const cyxwiz::test::paired_graph::Graph& g) {
        cyxwiz::CodeExportOptions options;
        options.timestamp = false;
        options.output_activation_left_out_node_id = -1;
        options.named_inputs = {{"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {}}};
        options.padded_targets = {"durations"};
        return cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    };
    const std::string with = code_of(cyxwiz::test::paired_graph::DurationsGraph({{T::MelSpectrogram, "Mel"}}));
    const std::string without = code_of(cyxwiz::test::paired_graph::DurationsGraph({}));
    // On a difference, the first line that differs, for the reader.
    std::string differs;
    if (with != without) {
        std::istringstream a(with), b(without);
        std::string line_a, line_b;
        for (int line = 1;; ++line) {
            const bool more_a = static_cast<bool>(std::getline(a, line_a));
            const bool more_b = static_cast<bool>(std::getline(b, line_b));
            if (!more_a && !more_b) break;
            if (line_a != line_b || more_a != more_b) {
                differs = " (line " + std::to_string(line) + ": '" + (more_a ? line_a : "") + "' against '" +
                          (more_b ? line_b : "") + "')";
                break;
            }
        }
    }
    Check(!with.empty() && with == without, "an unread Mel leaves the PyTorch export as it is without it" + differs);
}

// A graph with several losses (TOFIX251 251.15, design section 19): PyTorch
// writes a criterion per loss named after its target, a forward that returns
// each loss's prediction in the losses' order (node id order, whatever the
// node list's), and the loss as the sum of each loss times its weight, the
// weights written as they are. A padded target keeps its masked_loss.
void CheckSeveralLosses() {
    using T = gui::NodeType;
    namespace paired = cyxwiz::test::paired_graph;
    paired::Graph g = paired::PairedBase({}, "speech", {}, {}, T::MSELoss);
    g.Node(g.loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    g.Node(g.loss).parameters[cyxwiz::kLossWeightParameter] = "0.1";
    int adam = -1;
    for (const auto& node : g.nodes)
        if (node.type == T::Adam) adam = node.id;
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int head = g.Add(T::TimeDistributed, "Duration head", {{"units", "1"}});
    const int pool = g.Add(T::GlobalAvgPool, "Text pool");
    const int scores = g.Add(T::Dense, "Speaker scores", {{"units", "3"}});
    const int speaker_loss = g.Add(T::CrossEntropyLoss, "Speaker loss", {{cyxwiz::kLossWeightParameter, "2"}});
    g.Field("text", embedding);
    g.Link(embedding, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("durations", g.loss, 1);
    g.Link(embedding, pool);
    g.Link(pool, scores);
    g.Link(scores, speaker_loss, 0, 0);
    g.Field("speaker", speaker_loss, 1);
    g.Link(speaker_loss, adam);
    const auto export_of = [](const paired::Graph& graph, cyxwiz::CodeFramework framework) {
        cyxwiz::CodeExportOptions options;
        options.timestamp = false;
        options.output_activation_left_out_node_id = -1;
        options.named_inputs = {{"text", cyxwiz::kTextType, graph.PinId(graph.loader, "text", false), 0, {}}};
        options.padded_targets = {"durations"};
        return cyxwiz::ExportGraphCode(graph.nodes, graph.links, framework, options).code;
    };
    const std::string code = export_of(g, cyxwiz::CodeFramework::PyTorch);
    Check(Contains(code, "    criterion_durations = nn.MSELoss(reduction='none')\n") &&
              Contains(code, "    criterion_speaker = nn.CrossEntropyLoss(reduction='mean', ignore_index=-100, "
                             "label_smoothing=0.0)\n") &&
              !Contains(code, "    criterion = "),
          "several losses: a criterion per loss, named after its target");
    Check(Contains(code, "        return v" + std::to_string(head) + ", x  # one prediction per loss, in the losses' "
                         "order\n"),
          "several losses: the forward returns each loss's prediction, the durations' first");
    Check(Contains(code, "    #     for batch_idx, (text, durations, durations_lengths, speaker) in "
                         "enumerate(train_loader):\n") &&
              Contains(code, "    #         durations_pred, speaker_pred = model(text)\n") &&
              Contains(code, "    #         durations = torch.log1p(durations.float())  # Targets: log(1 + target)\n"),
          "several losses: the loop unpacks each target once, a padded one with its lengths, and names each "
          "prediction after its target");
    Check(Contains(code, "    #         loss = 0.1 * masked_loss(criterion_durations, durations_pred, durations, "
                         "durations_lengths, 'mean') + 2 * criterion_speaker(speaker_pred, speaker)\n"),
          "several losses: the loss is each loss times its weight, summed");
    paired::Graph reordered = g;
    std::reverse(reordered.nodes.begin(), reordered.nodes.end());
    Check(Contains(export_of(reordered, cyxwiz::CodeFramework::PyTorch),
                   "    #         durations_pred, speaker_pred = model(text)\n"),
          "several losses: in node id order, whatever the node list's order");
    // One loss of the same graph: the export as before, one criterion.
    paired::Graph one = g;
    one.nodes.erase(std::remove_if(one.nodes.begin(), one.nodes.end(),
                                   [&](const gui::MLNode& n) { return n.id == speaker_loss || n.id == scores ||
                                                                      n.id == pool; }),
                    one.nodes.end());
    one.links.erase(std::remove_if(one.links.begin(), one.links.end(),
                                   [&](const gui::NodeLink& l) {
                                       for (const int id : {speaker_loss, scores, pool})
                                           if (l.from_node == id || l.to_node == id) return true;
                                       return false;
                                   }),
                    one.links.end());
    const std::string single = export_of(one, cyxwiz::CodeFramework::PyTorch);
    Check(Contains(single, "    criterion = nn.MSELoss(reduction='none')\n") &&
              Contains(single, "    #         loss = 0.1 * masked_loss(criterion, output, durations, "
                               "durations_lengths, 'mean')\n") &&
              Contains(single, "        return x\n") && !Contains(single, "_pred"),
          "one loss: one criterion and one prediction, the loss times its weight 0.1");
    one.Node(g.loss).parameters[cyxwiz::kLossWeightParameter] = "1";
    Check(Contains(export_of(one, cyxwiz::CodeFramework::PyTorch),
                   "    #         loss = masked_loss(criterion, output, durations, durations_lengths, 'mean')\n"),
          "one loss of weight 1: the loss line as before");

    // Two losses on the durations, one on log(1 + durations), one on the
    // durations as they are: the log has its own name, so the second loss
    // reads the durations, not their log.
    paired::Graph shared = one;
    shared.Node(g.loss).parameters[cyxwiz::kLossWeightParameter] = "0.1";
    const int raw_head = shared.Add(T::TimeDistributed, "Raw duration head", {{"units", "1"}});
    const int raw_loss = shared.Add(T::L1Loss, "Raw duration loss");
    shared.Link(embedding, raw_head);
    shared.Link(raw_head, raw_loss, 0, 0);
    shared.Field("durations", raw_loss, 1);
    shared.Link(raw_loss, adam);
    const std::string both = export_of(shared, cyxwiz::CodeFramework::PyTorch);
    Check(Contains(both, "    #         durations_log = torch.log1p(durations.float())  # Targets: log(1 + target)\n") &&
              !Contains(both, "    #         durations = torch.log1p("),
          "a log of a target another loss reads as it is: its own name, the target left as it is");
    Check(Contains(both, "    #         loss = 0.1 * masked_loss(criterion_head1, head1_pred, durations_log, "
                         "durations_lengths, 'mean') + 1 * masked_loss(criterion_head2, head2_pred, durations, "
                         "durations_lengths, 'mean')\n"),
          "the log loss reads the log, the other loss the durations as they are");
    shared.Node(raw_loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    const std::string both_logged = export_of(shared, cyxwiz::CodeFramework::PyTorch);
    Check(Contains(both_logged, "    #         durations = torch.log1p(durations.float())  # Targets: log(1 + target)\n") &&
              !Contains(both_logged, "durations_log"),
          "two losses on log(1 + durations): the target replaced by its log once, as before");
}

// A padded target on a loss other than the first: the speaker's loss comes
// first (the lower node id), the durations' loss reads them by each row's
// length.
void CheckPaddedTargetOnSecondLoss() {
    using T = gui::NodeType;
    namespace paired = cyxwiz::test::paired_graph;
    paired::Graph g = paired::PairedBase({}, "speech");
    int adam = -1;
    for (const auto& node : g.nodes)
        if (node.type == T::Adam) adam = node.id;
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int pool = g.Add(T::GlobalAvgPool, "Text pool");
    const int scores = g.Add(T::Dense, "Speaker scores", {{"units", "3"}});
    const int head = g.Add(T::TimeDistributed, "Duration head", {{"units", "1"}});
    const int durations_loss = g.Add(T::MSELoss, "Duration loss");
    g.Field("text", embedding);
    g.Link(embedding, pool);
    g.Link(pool, scores);
    g.Link(scores, g.loss, 0, 0);
    g.Field("speaker", g.loss, 1);
    g.Link(embedding, head);
    g.Link(head, durations_loss, 0, 0);
    g.Field("durations", durations_loss, 1);
    g.Link(durations_loss, adam);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    options.named_inputs = {{"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {}}};
    options.padded_targets = {"durations"};
    const std::string code = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options).code;
    Check(Contains(code, "    criterion_durations = nn.MSELoss(reduction='none')\n") &&
              Contains(code, "    #     for batch_idx, (text, speaker, durations, durations_lengths) in "
                             "enumerate(train_loader):\n") &&
              Contains(code, "    #         speaker_pred, durations_pred = model(text)\n"),
          "a padded target on the second loss: its criterion per element, its lengths after it in the batch");
    Check(Contains(code, "    #         loss = 1 * criterion_speaker(speaker_pred, speaker) + 1 * "
                         "masked_loss(criterion_durations, durations_pred, durations, durations_lengths, 'mean')\n"),
          "a padded target on the second loss: that loss masked, the first as it is");
}

// Several losses where the branch walk does not go (two inputs): PyTorch
// refuses by name, as the other frameworks do.
void CheckSeveralLossesOutsideBranchForm() {
    Graph g;
    const int one = g.Add(gui::NodeType::DataInput, "One", {{"shape", "[4]"}});
    const int other = g.Add(gui::NodeType::DataInput, "Other", {{"shape", "[4]"}});
    const int head_a = g.Add(gui::NodeType::Dense, "Head A", {{"units", "1"}});
    const int head_b = g.Add(gui::NodeType::Dense, "Head B", {{"units", "1"}});
    const int loss_a = g.Add(gui::NodeType::MSELoss, "Loss A");
    const int loss_b = g.Add(gui::NodeType::L1Loss, "Loss B");
    const int adam = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(one, head_a);
    g.Connect(other, head_b);
    g.Connect(head_a, loss_a);
    g.Connect(head_b, loss_b);
    g.Connect(loss_a, adam);
    g.Connect(loss_b, adam);
    const std::string code = PyTorchOf(g);
    Check(Contains(code, "raise ValueError(") &&
              Contains(code, "code export writes a graph with several losses only with one input"),
          "several losses on two inputs: PyTorch refuses by name, got " + code.substr(0, 400));
}

// One loss of a Weight other than 1: every framework writes it (the run
// trains weight x loss); at 1 nothing changes.
void CheckOneLossWeight() {
    Graph g = Mlp();
    int loss = -1;
    for (const auto& node : g.nodes)
        if (node.type == gui::NodeType::CrossEntropyLoss) loss = node.id;
    const auto code_of = [&](cyxwiz::CodeFramework framework) {
        return cyxwiz::ExportGraphCode(g.nodes, g.links, framework).code;
    };
    Check(Contains(code_of(cyxwiz::CodeFramework::PyTorch), "    #         loss = criterion(") &&
              !Contains(code_of(cyxwiz::CodeFramework::TensorFlow), "loss_weights") &&
              !Contains(code_of(cyxwiz::CodeFramework::Keras), "loss_weights") &&
              Contains(code_of(cyxwiz::CodeFramework::PyCyxWiz), "            loss = loss_fn(predictions, y_train)\n"),
          "weight 1: no weight written");
    for (auto& node : g.nodes)
        if (node.id == loss) node.parameters[cyxwiz::kLossWeightParameter] = "0.5";
    Check(Contains(code_of(cyxwiz::CodeFramework::PyTorch), "    #         loss = 0.5 * criterion("),
          "PyTorch: the loss times its weight");
    Check(Contains(code_of(cyxwiz::CodeFramework::TensorFlow),
                   "        loss_weights=[0.5],  # the loss node's Weight\n"),
          "TensorFlow: compile's loss_weights");
    Check(Contains(code_of(cyxwiz::CodeFramework::Keras), "    loss_weights=[0.5],  # the loss node's Weight\n"),
          "Keras: compile's loss_weights");
    Check(Contains(code_of(cyxwiz::CodeFramework::PyCyxWiz), "            loss = 0.5 * loss_fn(predictions, y_train)\n"),
          "PyCyxWiz: the loss times its weight");
}

}  // namespace

// The PyTorch export of a Length Regulator (TOFIX251 251.16 commit 5, design
// tofix251_s16 section 28): the helper module before the model (one
// alignment matrix and one batched matmul; Speak rounds halves up with
// floor(x + 0.5), as the Engine does, never torch's round-half-to-even), the
// layer read with each input from its own source and the text's lengths, the
// frames' lengths it makes written for the frame encoder after it (its key
// padding), and the frame count left to the longest row's sum when the
// audio is no forward argument. The run's parts (AddSequenceLengthsToExport
// from the export's own compile) give the same text. TensorFlow, Keras and
// PyCyxWiz refuse it by name; a graph that is not on a Data Loader's named
// pins is refused in PyTorch. Fail-first: the export refused the regulator in
// every framework.
void CheckLengthRegulatorExport() {
    using T = gui::NodeType;
    namespace paired = cyxwiz::test::paired_graph;
    paired::Graph g = paired::PairedBase({}, "speech", {}, {}, T::L1Loss);
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int regulator = g.Add(T::LengthRegulator, "Regulator");
    const int frame_encoder = g.Add(T::TransformerEncoder, "Frame encoder",
                                    {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"}});
    const int head = g.Add(T::TimeDistributed, "Frames head", {{"units", "12"}});
    const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    g.Field("text", embedding);
    g.Link(embedding, regulator, 0, 0);
    g.Field("durations", regulator, 1);
    g.Link(regulator, frame_encoder);
    g.Link(frame_encoder, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("audio", mel);
    g.Link(mel, g.loss, 0, 1);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    options.named_inputs = {{"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {}, {regulator}},
                            {"durations", cyxwiz::kNumberListType, g.PinId(g.loader, "durations", false), std::nullopt, {}, {}}};
    options.made_lengths = {{regulator, "audio", {frame_encoder}}};
    options.padded_targets = {"audio"};
    const auto out = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options);
    const std::string& code = out.code;
    const std::string v = "v" + std::to_string(embedding);
    const std::string made = "v" + std::to_string(regulator);
    Check(Contains(code, "class LengthRegulator(nn.Module):\n") && !Contains(code, "class MonotonicAlignment") &&
              Contains(code, "        alignment = ((steps >= (end - durations)[:, None, :]) & (steps < end[:, None, :]))"
                             ".to(encodings.dtype)\n        return torch.bmm(alignment, encodings), "),
          "Length Regulator: its helper module, one alignment matrix and one batched matmul");
    Check(Contains(code, "        frames = torch.floor(frames * self.duration_scale + 0.5).clamp(min=1.0)\n") &&
              !Contains(code, "torch.round"),
          "Length Regulator: Speak rounds halves up (floor(x + 0.5)), as the Engine does, not to even");
    Check(Contains(code, ModuleOf(out, regulator) + " = LengthRegulator(predicted_form='log1p', duration_scale=1.0)\n"),
          "Length Regulator: the module takes the node's predicted form and duration scale");
    Check(Contains(code, "    def forward(self, text, durations):\n") &&
              Contains(code, "        text_lengths = (text != 0).sum(dim=1).clamp(min=1).cpu()\n") &&
              !Contains(code, "text_key_padding"),
          "Length Regulator: the text's lengths are written for it (no attention reads the text)");
    Check(Contains(code, "        " + v + " = x\n        x, " + made + "_lengths = " + ModuleOf(out, regulator) + "(" + v +
                             ", durations, None, text_lengths)  # each character's vector repeated by its durations\n"),
          "Length Regulator: each input from its own source (Predicted unwired: None), the text's lengths, no "
          "max_frames when the audio is no argument");
    Check(Contains(code, "        " + made + "_key_padding = torch.arange(x.size(1), device=x.device)[None, :] >= " +
                             made + "_lengths.to(x.device)[:, None]  # True: a frame past the row's own, no attention\n") &&
              Contains(code, "        x = " + ModuleOf(out, frame_encoder) + "(x, src_key_padding_mask=" + made +
                                 "_key_padding)\n"),
          "Length Regulator: the frame encoder hides the frames past each row's made length");
    Check(Contains(code, "    #     for batch_idx, (text, durations, audio, audio_lengths) in enumerate(train_loader):\n") &&
              Contains(code, "    #         loss = masked_loss(criterion, output, audio, audio_lengths, 'mean')\n"),
          "Length Regulator: the loop's target is the audio (through its Mel node), masked by its lengths");

    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    plain.output_activation_left_out_node_id = -1;
    Check(cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, plain).code == code,
          "Length Regulator: the parts from the export's own compile give the same text");

    for (const auto& [framework, name] : std::vector<std::pair<cyxwiz::CodeFramework, std::string>>{
             {cyxwiz::CodeFramework::TensorFlow, "TensorFlow"},
             {cyxwiz::CodeFramework::Keras, "Keras"},
             {cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz"}})
        Check(Contains(cyxwiz::ExportGraphCode(g.nodes, g.links, framework, options).code,
                       "Regulator: " + name +
                           " export does not support the Length Regulator; export to PyTorch, or train it in Studio"),
              name + ": the Length Regulator is refused by name");

    Graph rows;
    const int ids = rows.Add(T::DataInput, "Ids");
    const int embed = rows.Add(T::Embedding, "Embed", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int lone = rows.Add(T::LengthRegulator, "Lone regulator");
    const int frames = rows.Add(T::TimeDistributed, "Frames", {{"units", "4"}});
    const int loss = rows.Add(T::MSELoss, "Loss");
    rows.Connect(ids, embed);
    rows.Connect(embed, lone);
    rows.Connect(lone, frames);
    rows.Connect(frames, loss);
    Check(Contains(PyTorchOf(rows), "Lone regulator: code export writes the Length Regulator only in a graph on a Data "
                                    "Loader\\'s named pins; train it in Studio"),
          "PyTorch: a Length Regulator off a Data Loader's named pins is refused by name");
}

// The PyTorch export of Monotonic Alignment (TOFIX251 251.16a commit 5, design
// tofix251_s16 section 28), on the aligner graph: the search as a helper
// module under no gradient (the score as one batched matmul, a strict tie
// staying on the token), read with the text's lengths and the audio's; the
// two regulators on its durations take the audio's padded length as their
// frame count; the forward returns the durations after the predictions, and
// the loop trains the duration head on them (log(1 + target), one per
// character: the text's lengths). The run's parts give the same text; the
// other frameworks refuse it by name.
void CheckMonotonicAlignmentExport() {
    namespace paired = cyxwiz::test::paired_graph;
    paired::Aligner a = paired::AlignerGraph(4);
    auto& g = a.g;
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    options.named_inputs = {{"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {}, {a.aligner, a.prior, a.decoder}},
                            {"audio", cyxwiz::kSoundType, g.PinId(g.loader, "audio", false), std::nullopt, {}, {a.aligner}}};
    options.made_lengths = {{a.prior, "audio", {}}, {a.decoder, "audio", {}}};
    options.padded_targets = {"audio"};
    const auto out = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options);
    const std::string& code = out.code;
    {
        // Speak only: the code is the same but for the line that says so.
        auto speaking = g;
        const int sound = speaking.Add(gui::NodeType::MelToAudio, "Speech\nimport os");
        speaking.Link(a.frames_head, sound);
        for (const auto framework : {cyxwiz::CodeFramework::PyTorch, cyxwiz::CodeFramework::Keras}) {
            const auto with = cyxwiz::ExportGraphCode(speaking.nodes, speaking.links, framework, options).code;
            const auto without = cyxwiz::ExportGraphCode(g.nodes, g.links, framework, options).code;
            Check(!without.empty() && with == "# Mel to Audio 'Speech import os' is left out: it turns the Mel into sound "
                                              "in Speak only and takes no part in training.\n" + without,
                  "a Mel to Audio node is left out of the code, with a comment");
        }
    }
    const auto v = [](int id) { return "v" + std::to_string(id); };
    Check(Contains(code, "class MonotonicAlignment(nn.Module):\n") && Contains(code, "        with torch.no_grad():\n") &&
              Contains(code, "torch.bmm(y, mu.transpose(1, 2))") &&
              Contains(code, "            moves[:, j] = prev > value  # strict: a tie stays on the token\n"),
          "Monotonic Alignment: its helper module, no gradient, the score as one batched matmul, a tie stays");
    Check(Contains(code, ModuleOf(out, a.aligner) + " = MonotonicAlignment()\n") &&
              Contains(code, "    def forward(self, text, audio, audio_lengths=None):\n"),
          "Monotonic Alignment: its module; the forward takes the audio's lengths");
    Check(Contains(code, "        x = " + ModuleOf(out, a.aligner) + "(" + v(a.means_head) + ", " + v(a.mel) +
                             ", text_lengths, audio_lengths)  # each character's frames, found with no gradient\n"),
          "Monotonic Alignment: the Means and the Frames from their sources, the text's lengths, the audio's");
    Check(Contains(code, "        x, _ = " + ModuleOf(out, a.prior) + "(" + v(a.means_head) + ", " + v(a.aligner) +
                             ", None, text_lengths, max_frames=audio.size(1))") &&
              Contains(code, "        x, _ = " + ModuleOf(out, a.decoder) + "(" + v(a.embedding) + ", " + v(a.aligner) +
                                 ", " + v(a.duration_head) + ", text_lengths, max_frames=audio.size(1))"),
          "Monotonic Alignment: the regulators read its durations and take the audio's padded length as the frame "
          "count");
    Check(Contains(code, "        return x, " + v(a.prior) + ", " + v(a.duration_head) + ", " + v(a.aligner) +
                             "  # one prediction per loss, in the losses' order, then the durations each aligner made "
                             "(a loss's target)\n"),
          "Monotonic Alignment: the forward returns its durations after the predictions");
    Check(Contains(code, "    #     for batch_idx, (text, audio, audio_lengths) in enumerate(train_loader):\n") &&
              Contains(code, "    #         head1_pred, head2_pred, head3_pred, aligned_durations = model(text, audio, "
                             "audio_lengths)\n") &&
              Contains(code, "    #         aligned_durations_lengths = (text != 0).sum(dim=1).clamp(min=1)  # one per "
                             "character: the text's lengths\n") &&
              Contains(code, "    #         aligned_durations = torch.log1p(aligned_durations.float())  # Targets: "
                             "log(1 + target)\n") &&
              Contains(code, " + 1 * masked_loss(criterion_head3, head3_pred, aligned_durations, "
                             "aligned_durations_lengths, 'mean')\n"),
          "Monotonic Alignment: the loop trains the duration head on the durations the model made, by the text's "
          "lengths");

    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    plain.output_activation_left_out_node_id = -1;
    Check(cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, plain).code == code,
          "Monotonic Alignment: the parts from the export's own compile give the same text");
    for (const auto& [framework, name] : std::vector<std::pair<cyxwiz::CodeFramework, std::string>>{
             {cyxwiz::CodeFramework::TensorFlow, "TensorFlow"},
             {cyxwiz::CodeFramework::Keras, "Keras"},
             {cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz"}})
        Check(Contains(cyxwiz::ExportGraphCode(g.nodes, g.links, framework, options).code,
                       "Aligner: " + name +
                           " export does not support Monotonic Alignment; export to PyTorch, or train it in Studio"),
              name + ": Monotonic Alignment is refused by name");
}

// The PyTorch export of the recordings' pitch (TOFIX251 251.20b, design
// tofix251_s20b section 9), on the aligner graph with AddPitch: `pitch` and
// `voiced` are two more arguments of the forward, beside the features, with a
// comment that says the script does not measure them; the Duration Average is a
// helper module under no gradient, read with the voiced frames as its weights
// and the aligner's durations; its Conv1D is masked by the text's lengths; the
// forward returns the average after the aligner's durations and the loop trains
// the pitch head on it, as it is (no log). The run's parts give the same text;
// a graph with only that loss, one off a Data Loader's named pins and the other
// frameworks are refused by name. Fail-first: every framework refused it.
void CheckDurationAverageExport() {
    using T = gui::NodeType;
    namespace paired = cyxwiz::test::paired_graph;
    paired::Aligner a = paired::AlignerGraph(4);
    auto& g = a.g;
    const paired::PitchParts p = paired::AddPitch(g, a.decoder);
    const auto pin = [](paired::Graph& graph, int node, size_t output) { return graph.Node(node).outputs.at(output).id; };
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = -1;
    options.named_inputs = {
        {"text", cyxwiz::kTextType, g.PinId(g.loader, "text", false), 0, {p.conv}, {a.aligner, a.prior, a.decoder, p.average}},
        {"audio", cyxwiz::kSoundType, g.PinId(g.loader, "audio", false), std::nullopt, {}, {a.aligner}},
        {"pitch", "", pin(g, p.pitch, 0), std::nullopt, {}, {}},
        {"voiced", "", pin(g, p.pitch, 1), std::nullopt, {}, {}}};
    options.made_lengths = {{a.prior, "audio", {}}, {a.decoder, "audio", {}}};
    options.padded_targets = {"audio"};
    const auto out = cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, options);
    const std::string& code = out.code;
    const auto v = [](int id) { return "v" + std::to_string(id); };
    const size_t helper = code.find("class DurationAverage(nn.Module):\n");
    const std::string average = helper == std::string::npos ? std::string() : code.substr(helper, 2600);
    Check(Contains(average, "        with torch.no_grad():\n            if values is None:\n") &&
              Contains(average, "            total = torch.bmm(alignment.transpose(1, 2), torch.stack([weighted, weight], 2))\n"
                                "            return torch.where(total[:, :, 1:] != 0, total[:, :, :1] / total[:, :, 1:], 0.0)\n"),
          "Duration Average: its helper module, no gradient, the weighted mean by one batched matmul, 0 without a weight");
    Check(Contains(code, ModuleOf(out, p.average) + " = DurationAverage()\n") &&
              Contains(code, "    def forward(self, text, audio, pitch, voiced, audio_lengths=None):\n") &&
              Contains(code, "        # pitch, voiced: [batch, frames, 1] on the audio's frames, measured by the Engine's "
                             "Pitch node and not by this script: "),
          "Duration Average: its module; the forward takes pitch and voiced and says who measures them");
    Check(Contains(code, "        x = " + ModuleOf(out, p.average) + "(pitch, voiced, " + v(a.aligner) + ", " + v(p.head) +
                             ", text_lengths)  # each character's mean over its frames, no gradient\n        " +
                             v(p.average) + " = x\n"),
          "Duration Average: the pitch, the voiced frames as weights, the aligner's durations, the head's values and "
          "the text's lengths");
    Check(Contains(code, "        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)  # the padding after each "
                         "row's own steps\n        x = " + ModuleOf(out, p.conv) + "(x.transpose(1, 2)).transpose(1, 2)") &&
              Contains(code, "        x = " + v(a.embedding) + " + " + v(p.conv) + "\n") &&
              Contains(code, "        x, _ = " + ModuleOf(out, a.decoder) + "(" + v(p.sum) + ", " + v(a.aligner)),
          "Duration Average: its Conv1D over the text's own characters, added to the text the decoder repeats");
    Check(Contains(code, "        return x, " + v(a.prior) + ", " + v(a.duration_head) + ", " + v(p.head) + ", " +
                             v(a.aligner) + ", " + v(p.average) +
                             "  # one prediction per loss, in the losses' order, then the targets the model made (a pitch, "
                             "or durations, per character)\n"),
          "Duration Average: the forward returns it after the predictions and the aligner's durations");
    Check(Contains(code, "    #     for batch_idx, (text, audio, pitch, voiced, audio_lengths) in enumerate(train_loader):\n") &&
              Contains(code, "    #         head1_pred, head2_pred, head3_pred, head4_pred, aligned_durations, average_pitch = "
                             "model(text, audio, pitch, voiced, audio_lengths)\n") &&
              Contains(code, "    #         average_pitch_lengths = (text != 0).sum(dim=1).clamp(min=1)  # one per character: "
                             "the text's lengths\n") &&
              Contains(code, " + 0.1 * masked_loss(criterion_head4, head4_pred, average_pitch, average_pitch_lengths, "
                             "'mean')\n") &&
              !Contains(code, "torch.log1p(average_pitch"),
          "Duration Average: the loop trains the pitch head on it, as it is, by the text's lengths");

    cyxwiz::CodeExportOptions plain;
    plain.timestamp = false;
    plain.output_activation_left_out_node_id = -1;
    Check(cyxwiz::ExportGraphCode(g.nodes, g.links, cyxwiz::CodeFramework::PyTorch, plain).code == code,
          "Duration Average: the parts from the export's own compile give the same text");
    for (const auto& [framework, name] : std::vector<std::pair<cyxwiz::CodeFramework, std::string>>{
             {cyxwiz::CodeFramework::TensorFlow, "TensorFlow"},
             {cyxwiz::CodeFramework::Keras, "Keras"},
             {cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz"}})
        Check(Contains(cyxwiz::ExportGraphCode(g.nodes, g.links, framework, options).code,
                       "Pitch: " + name + " export does not support the recordings\\' pitch; export to PyTorch, or "
                                          "train it in Studio"),
              name + ": the recordings' pitch is refused by name");

    // Two Duration Averages: each target by its node's id.
    paired::Graph twice = g;
    const int second = twice.Add(T::DurationAverage, "Second average");
    const int second_head = twice.Add(T::TimeDistributed, "Second head", {{"units", "1"}});
    const int second_loss = twice.Add(T::MSELoss, "Second loss");
    twice.Link(p.pitch, second, 0, 0);
    twice.Link(p.pitch, second, 1, 1);
    twice.Link(a.aligner, second, 0, 2);
    twice.Link(a.embedding, second_head);
    twice.Link(second_head, second_loss, 0, 0);
    twice.Link(second, second_loss, 0, 1);
    twice.Link(second_loss, a.adam);
    const std::string both = cyxwiz::ExportGraphCode(twice.nodes, twice.links, cyxwiz::CodeFramework::PyTorch, options).code;
    const std::string names = "average_pitch_" + std::to_string(p.average) + ", average_pitch_" + std::to_string(second);
    Check(Contains(both, "aligned_durations, " + names + " = model(") &&
              Contains(both, "(pitch, voiced, " + v(a.aligner) + ", None, "),
          "two Duration Averages: two targets, each by its node's id; Predicted unwired: None");

    // Its loss alone: the one-loss loop has no target made by the model.
    paired::Graph alone = paired::PairedBase({}, "speech", {}, {}, T::MSELoss);
    const int text = alone.Add(T::Embedding, "Text embedding", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int head = alone.Add(T::TimeDistributed, "Pitch head", {{"units", "1"}});
    const int pitch = alone.Add(T::Pitch, "Pitch");
    const int mean = alone.Add(T::DurationAverage, "Pitch average");
    alone.Field("audio", alone.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "4"}}));
    alone.Field("text", text);
    alone.Link(text, head);
    alone.Link(head, alone.loss, 0, 0);
    alone.Field("audio", pitch);
    alone.Link(pitch, mean, 0, 0);
    alone.Link(pitch, mean, 1, 1);
    alone.Field("durations", mean, 2);
    alone.Link(mean, alone.loss, 0, 1);
    cyxwiz::CodeExportOptions parts;
    parts.timestamp = false;
    parts.output_activation_left_out_node_id = -1;
    parts.named_inputs = {{"text", cyxwiz::kTextType, alone.PinId(alone.loader, "text", false), 0, {}, {mean}},
                          {"durations", cyxwiz::kNumberListType, alone.PinId(alone.loader, "durations", false), std::nullopt, {}, {}},
                          {"pitch", "", pin(alone, pitch, 0), std::nullopt, {}, {}},
                          {"voiced", "", pin(alone, pitch, 1), std::nullopt, {}, {}}};
    Check(Contains(cyxwiz::ExportGraphCode(alone.nodes, alone.links, cyxwiz::CodeFramework::PyTorch, parts).code,
                   "Loss: code export writes a loss on the Duration Average\\'s output only beside the loss that trains the "
                   "Mel (the one-loss loop has no target made by the model); train it in Studio"),
          "PyTorch: the pitch loss alone is refused by name");

    Graph rows;
    const int ids = rows.Add(T::DataInput, "Ids");
    const int embed = rows.Add(T::Embedding, "Embed", {{"num_embeddings", "12"}, {"embedding_dim", "8"}});
    const int lone = rows.Add(T::DurationAverage, "Lone average");
    const int frames = rows.Add(T::TimeDistributed, "Frames", {{"units", "4"}});
    const int loss = rows.Add(T::MSELoss, "Loss");
    rows.Connect(ids, embed);
    rows.Connect(embed, lone);
    rows.Connect(lone, frames);
    rows.Connect(frames, loss);
    Check(Contains(PyTorchOf(rows), "Lone average: code export writes the Duration Average only in a graph on a Data "
                                    "Loader\\'s named pins; train it in Studio"),
          "PyTorch: a Duration Average off a Data Loader's named pins is refused by name");
    Check(Contains(cyxwiz::ExportGraphCode(rows.nodes, rows.links, cyxwiz::CodeFramework::Keras, {}).code,
                   "Lone average: Keras export does not support the Duration Average; export to PyTorch, or train it in "
                   "Studio"),
          "Keras: a Duration Average is refused by name");
}

// A graph that takes noise out of recordings (TOFIX251 251.21d): the forward
// takes what the layers read and the noisy sound, never the clean one; the mask
// and the two losses are classes of the script; the loop compares the one
// cleaned sound with the clean clips twice, by their own samples. Its text
// against PyTorch: test_oracle_train.
void CheckNoiseRemovalExport() {
    namespace noisy = cyxwiz::test::noise_graph;
    using noisy::T;
    // Compile reads the clips' rate and length from the loaded set.
    noisy::InstallRecordings();
    const noisy::NoiseRemoval n = noisy::NoiseRemovalGraph();
    const auto export_of = [](const noisy::Graph& g, cyxwiz::CodeFramework framework = cyxwiz::CodeFramework::PyTorch) {
        cyxwiz::CodeExportOptions options;
        options.timestamp = false;
        options.output_activation_left_out_node_id = -1;
        return cyxwiz::ExportGraphCode(g.nodes, g.links, framework, options);
    };
    const auto out = export_of(n.g);
    const std::string& code = out.code;
    const std::string sigmoid = "v" + std::to_string(n.sigmoid);
    Check(Contains(code, "class ApplyMask(nn.Module):\n") && Contains(code, "class SISDRLoss(nn.Module):\n") &&
              Contains(code, "class MultiResolutionStftLoss(nn.Module):\n") && !Contains(code, "def masked_loss("),
          "noise removal: the mask and the losses are classes of the script, and no loss is per element");
    Check(Contains(code, "# - Audio Augmentation 'Noise': applies_to = all, noise_probability = 1, snr_min_db = 0, "
                         "snr_max_db = 5, "),
          "an Audio Augmentation on every clip is not called one of the training clips");
    Check(Contains(code, ModuleOf(out, n.gru) + " = nn.GRU(input_size=65, hidden_size=8, ") &&
              Contains(code, ModuleOf(out, n.mask) + " = ApplyMask(n_fft=128, win_length=128, hop_length=32, "
                                                     "window='hann', center=True, pad_mode='reflect', "
                                                     "complex_mask=False)\n"),
          "Apply Mask: the frames of the Spectrogram its mask is made from");
    Check(Contains(code, "    def forward(self, audio, sound, sound_lengths=None):\n"
                         "        # audio: the noisy sound as the layers read it (after a feature node: its features, "
                         "scaled by Normalize when the graph has one); sound: the same noisy sound, [batch, samples, 1]\n") &&
              Contains(code, "        x = audio\n        x, h_n = " + ModuleOf(out, n.gru) + "(x)\n        x = " +
                                 ModuleOf(out, n.head) + "(x)\n        x = torch.sigmoid(x)\n        " + sigmoid +
                                 " = x\n        x = " + ModuleOf(out, n.mask) + "(" + sigmoid +
                                 ", sound, sound_lengths)  # the mask on the noisy sound's spectrum, back to sound\n"
                                 "        return x, x  # one prediction per loss, in the losses' order\n"),
          "Apply Mask: the features to the layers, the sound to the mask, the cleaned sound to both losses");
    Check(Contains(code, "    criterion_head1 = SISDRLoss(zero_mean=False)\n"
                         "    criterion_head2 = MultiResolutionStftLoss(sample_rate=8000, resolutions_ms=[(10, 2), "
                         "(25, 5), (50, 10)], convergence_weight=1, magnitude_weight=1)\n") &&
              Contains(code, "    #     for batch_idx, (audio, sound, sound_lengths, clean, clean_lengths) in "
                             "enumerate(train_loader):\n") &&
              Contains(code, "    #         head1_pred, head2_pred = model(audio, sound, sound_lengths)\n"
                             "    #         loss = 1 * criterion_head1(head1_pred, clean, clean_lengths) + 0.5 * "
                             "criterion_head2(head2_pred, clean, clean_lengths)\n"),
          "the losses: their settings, the recordings' rate, the clean clips once, each over its own samples");

    noisy::NoiseRemoval other = noisy::NoiseRemovalGraph({{"applies_to", "train"}},
                                                         {{"win_length", "100"}, {"window", "hamming"}, {"center", "true"}});
    other.g.Node(other.mask).parameters["mask"] = "complex";
    other.g.Node(other.head).parameters["units"] = "130";
    other.g.Node(other.si_sdr).parameters["zero_mean"] = "true";
    noisy::Remove(other.g, other.stft);
    const std::string one = export_of(other.g).code;
    Check(Contains(one, "# - Audio Augmentation 'Noise' (training clips only)") &&
              Contains(one, "win_length=100, hop_length=32, window='hamming', center=True, pad_mode='reflect', "
                            "complex_mask=True)\n") &&
              Contains(one, "    criterion = SISDRLoss(zero_mean=True)\n") &&
              Contains(one, "    #         loss = criterion(output, clean, clean_lengths)\n") &&
              !Contains(one, "class MultiResolutionStftLoss"),
          "one loss, a complex mask and other frames: each setting reaches the script");

    // Whole recordings: the layers read each one's own frames as well.
    noisy::InstallRecordings(static_cast<int64_t>(noisy::kSamples), 1200);
    const std::string whole = export_of(n.g).code;
    Check(Contains(whole, "    def forward(self, audio, sound, audio_lengths=None, sound_lengths=None):\n") &&
              Contains(whole, "        x = nn.utils.rnn.pack_padded_sequence(x, audio_lengths, batch_first=True, "
                              "enforce_sorted=False)\n") &&
              Contains(whole, "model(audio, sound, audio_lengths, sound_lengths)\n"),
          "whole recordings: the features come with each one's frames");
    noisy::InstallRecordings();

    for (const auto& [framework, name] : std::vector<std::pair<cyxwiz::CodeFramework, std::string>>{
             {cyxwiz::CodeFramework::TensorFlow, "TensorFlow"},
             {cyxwiz::CodeFramework::Keras, "Keras"},
             {cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz"}})
        Check(Contains(export_of(n.g, framework).code, "Cleaned sound: " + name + " export does not support the Apply Mask; "
                                                       "export to PyTorch, or train it in Studio"),
              name + ": Apply Mask is refused by name");

    // The layers give the sound themselves: only the losses are PyTorch's.
    noisy::NoiseRemoval straight = noisy::NoiseRemovalGraph();
    noisy::Graph& g = straight.g;
    g.Node(straight.head).parameters["units"] = "1";
    noisy::Rewire(g, straight.gru, 0, straight.augment);
    for (const int loss : {straight.si_sdr, straight.stft}) noisy::Rewire(g, loss, 0, straight.head);
    for (const int gone : {straight.mask, straight.sigmoid, straight.scale, straight.spectrogram}) noisy::Remove(g, gone);
    const std::string samples = export_of(g).code;
    Check(Contains(samples, "    def forward(self, audio):\n        # audio: the noisy sound as the layers read it") &&
              !Contains(samples, "class ApplyMask") &&
              Contains(samples, "criterion_head1(head1_pred, clean, clean_lengths)"),
          "a model on the samples themselves takes one sound, and its losses the clean one");
    Check(Contains(export_of(g, cyxwiz::CodeFramework::Keras).code,
                   "SI-SDR compares sounds, and code export writes that for PyTorch only yet; export PyTorch or train it in "
                   "Studio"),
          "Keras: a loss on sounds is refused by name");

    // No loss compares its sound: nothing says what the forward should take.
    noisy::NoiseRemoval alone = noisy::NoiseRemovalGraph();
    noisy::Remove(alone.g, alone.si_sdr);
    noisy::Remove(alone.g, alone.stft);
    Check(Contains(export_of(alone.g).code,
                   "Cleaned sound: code export writes the Apply Mask only in a graph whose losses compare its sound with the "
                   "clean clips; compile the graph to see what is missing"),
          "PyTorch: an Apply Mask that no loss reads is refused by name");
    cyxwiz::SetGraphDatasetCatalog({});
    cyxwiz::SetGraphCompilerDatasetHooks({});
}

// The layers and the loss of a graph that tells people apart (TOFIX251
// 251.21e), and Squeeze-Excitation: written for PyTorch with the settings of
// the graph, reading each row's own steps; refused by name when the classes
// are not known and for the other frameworks. That the classes in the script
// compute what the Engine's layers do is
// computation_truth/reference/verify_speaker_code_export.py's to show.
void CheckSpeakerExport(bool dump = false) {
    struct Speaker {
        Graph graph;
        int squeeze = 0, pool = 0, scores = 0, loss = 0;
    };
    const auto speaker = [](std::map<std::string, std::string> classes, std::map<std::string, std::string> margin) {
        Speaker s;
        Graph& g = s.graph;
        const int clips = g.Add(gui::NodeType::DataInput, "Clips", {{"file_category", "audio"}});
        const int mfcc = g.Add(gui::NodeType::MFCC, "MFCC", {{"n_mfcc", "13"}});
        s.squeeze = g.Add(gui::NodeType::SqueezeExcitation, "Squeeze",
                          {{"width_mode", "reduction"}, {"reduction", "4"}, {"gate", "hardsigmoid"}});
        s.pool = g.Add(gui::NodeType::AttentivePool, "Pool", {{"attention_size", "8"}});
        const int voice = g.Add(gui::NodeType::Dense, "Voice", {{"units", "16"}});
        s.scores = g.Add(gui::NodeType::CosineDense, "People", std::move(classes));
        s.loss = g.Add(gui::NodeType::AngularMarginLoss, "Margin", std::move(margin));
        const int pairs = g.Add(gui::NodeType::PairMetrics, "Pairs");
        const int adam = g.Add(gui::NodeType::Adam, "Adam");
        const int loader = g.Add(gui::NodeType::DataLoader, "Batches");
        g.Connect(clips, mfcc);
        g.Connect(mfcc, loader);
        g.Connect(loader, s.squeeze);
        g.Connect(loader, s.loss, 1, 1);
        g.Connect(s.squeeze, s.pool);
        g.Connect(s.pool, voice);
        g.Connect(voice, s.scores);
        g.Connect(voice, pairs);
        g.Connect(s.scores, s.loss);
        g.Connect(s.loss, adam);
        return s;
    };
    const std::map<std::string, std::string> typed = {{"classes", "typed"}, {"num_classes", "5"}, {"scale", "20"}};
    const Speaker grown = speaker(typed, {{"margin", "0.3"}, {"grow_epochs", "5"}});
    const cyxwiz::ClipsOfUnnamedDataset clip_shape({16000, 16000});
    const std::string code = PyTorchOf(grown.graph);
    if (dump) {
        std::cout << "BEGIN speaker\n" << code << "\nEND speaker\n" << std::flush;
        return;
    }
    Check(Contains(code, "scores.gather(1, index)") && !Contains(code, "F.one_hot("),
          "the margin moves the selected class without a dense identity mask");
    Check(Contains(code, "self.layer0 = SqueezeExcitation(reduction=4, activation='relu', gate='hardsigmoid', bias=True)\n") &&
              Contains(code, "self.layer1 = AttentivePool(attention_size=8, context=True)\n") &&
              Contains(code, "self.layer3 = CosineDense(classes=5, scale=20)\n"),
          "the speaker layers are written with the graph's settings");
    for (const char* name : {"SqueezeExcitation", "AttentivePool", "CosineDense", "AngularMarginLoss"}) {
        const std::string head = std::string("class ") + name + "(";
        Check(Contains(code, head) && code.find(head) < code.find("class GeneratedModel(") &&
                  code.find(head) == code.rfind(head),
              std::string(name) + " is written once, before the model");
    }
    Check(!Contains(PyTorchOf(Mlp()), "class AttentivePool"), "a graph without them does not get their classes");
    Check(Contains(code, "        x = self.layer0(x)\n        x = self.layer1(x)\n        x = self.layer2(x)\n"
                         "        x = self.layer3(x)\n        return x\n"),
          "the model gives the class scores: the Pair Metrics on the layer before them changes nothing");
    Check(Contains(code, "    criterion = AngularMarginLoss(scale=20, margin=0.3)\n") &&
              Contains(code, "    # for epoch in range(num_epochs):\n    #     criterion.margin = 0.3 * min(epoch / 4, 1.0)"),
          "the loss has the Cosine Dense's scale, and its margin grows from 0 over the epochs of the graph");
    Check(!Contains(PyTorchOf(speaker(typed, {{"margin", "0.3"}, {"grow_epochs", "1"}}).graph), "criterion.margin ="),
          "a margin that is whole from the start is not set again");

    cyxwiz::CodeExportOptions whole;
    whole.timestamp = false;
    whole.lengths_argument = true;
    whole.packed_layer_nodes = {grown.squeeze, grown.pool};
    const std::string padded =
        cyxwiz::ExportGraphCode(grown.graph.nodes, grown.graph.links, cyxwiz::CodeFramework::PyTorch, whole).code;
    Check(Contains(padded, "    def forward(self, x, lengths=None):") && Contains(padded, "x = self.layer0(x, lengths)\n") &&
              Contains(padded, "x = self.layer1(x, lengths)\n"),
          "whole clips: both layers read each clip's own steps");

    // After a Conv1D that halves the steps, each row has fewer of its own.
    Graph halved;
    const int tokens = halved.Add(gui::NodeType::DataInput, "Tokens", {{"shape", "[12]"}});
    const int embed = halved.Add(gui::NodeType::Embedding, "Embed", {{"num_embeddings", "20"}, {"embedding_dim", "6"}});
    const int conv = halved.Add(gui::NodeType::Conv1D, "Half",
                                {{"filters", "8"}, {"kernel_size", "3"}, {"stride", "2"}, {"padding", "valid"}});
    const int squeeze = halved.Add(gui::NodeType::SqueezeExcitation, "Squeeze");
    const int pool = halved.Add(gui::NodeType::AttentivePool, "Pool", {{"context", "false"}});
    const int people = halved.Add(gui::NodeType::CosineDense, "People", typed);
    halved.Connect(tokens, embed);
    halved.Connect(embed, conv);
    halved.Connect(conv, squeeze);
    halved.Connect(squeeze, pool);
    halved.Connect(pool, people);
    halved.Connect(people, halved.Add(gui::NodeType::AngularMarginLoss, "Margin"));
    cyxwiz::CodeExportOptions rows;
    rows.timestamp = false;
    rows.token_pad_id = 0;
    rows.packed_layer_nodes = {conv, squeeze, pool};
    const std::string windowed =
        cyxwiz::ExportGraphCode(halved.nodes, halved.links, cyxwiz::CodeFramework::PyTorch, rows).code;
    Check(Contains(windowed, "def steps_after(lengths, add, stride, shortest):") &&
              Contains(windowed, "x = self.layer2(x, steps_after(lengths, -1, 2, 3))") &&
              Contains(windowed, "x = self.layer3(x, steps_after(lengths, -1, 2, 3))") &&
              Contains(windowed, "context=False"),
          "after a Conv1D both layers read the steps it leaves of each row");

    const auto refused = [](const Graph& g, const std::string& words, const std::string& what,
                            cyxwiz::CodeFramework framework = cyxwiz::CodeFramework::PyTorch) {
        const std::string out = cyxwiz::ExportGraphCode(g.nodes, g.links, framework).code;
        Check(Contains(out, words) && Contains(out, "raise ValueError(") && !Contains(out, "class GeneratedModel"), what);
    };
    refused(speaker({}, {}).graph,
            "People: it has one output for each Train class, and code export cannot count them; load the data, or set "
            "Classes to Typed and type their number",
            "classes nobody counted: refused, with the way out");
    refused(speaker({{"classes", "typed"}, {"num_classes", "1"}}, {}).graph, "People: Number of classes must be a whole number from 2",
            "a setting Compile refuses is refused in the same words");
    Graph plain;
    const int data = plain.Add(gui::NodeType::DataInput, "Data", {{"shape", "[8]"}});
    const int dense = plain.Add(gui::NodeType::Dense, "Head", {{"units", "3"}});
    plain.Connect(data, dense);
    plain.Connect(dense, plain.Add(gui::NodeType::AngularMarginLoss, "Margin"));
    refused(plain, "Margin: it reads the scores and the scale of a Cosine Dense, and none is linked to its Predictions",
            "a margin loss on a Dense: refused, naming what it needs");
    refused(grown.graph, "Squeeze: TensorFlow export does not support Squeeze-Excitation; export to PyTorch",
            "TensorFlow refuses Squeeze-Excitation by name", cyxwiz::CodeFramework::TensorFlow);
    Graph alone;
    const int row = alone.Add(gui::NodeType::DataInput, "Data", {{"shape", "[8]"}});
    const int faces = alone.Add(gui::NodeType::CosineDense, "Faces", typed);
    alone.Connect(row, faces);
    refused(alone, "Faces: Keras export does not support the Cosine Dense; export to PyTorch",
            "Keras refuses a Cosine Dense by name", cyxwiz::CodeFramework::Keras);

    // On a feature map the places of the map are the steps, and what follows
    // still reads a feature map.
    Graph image;
    const int pixels = image.Add(gui::NodeType::DataInput, "Pixels", {{"shape", "[64]"}});
    const int shaped = image.Add(gui::NodeType::Reshape, "Image", {{"shape", "8,8,1"}});
    const int stem = image.Add(gui::NodeType::Conv2D, "Stem", {{"filters", "8"}, {"kernel_size", "3"}});
    const int gate = image.Add(gui::NodeType::SqueezeExcitation, "Gate",
                               {{"width_mode", "exact"}, {"squeeze_channels", "3"}, {"use_bias", "false"}});
    const int norm = image.Add(gui::NodeType::BatchNorm, "Norm");
    const int average = image.Add(gui::NodeType::GlobalAvgPool, "Average");
    image.Connect(pixels, shaped);
    image.Connect(shaped, stem);
    image.Connect(stem, gate);
    image.Connect(gate, norm);
    image.Connect(norm, average);
    image.Connect(average, image.Add(gui::NodeType::Dense, "Head", {{"units", "2"}}));
    const std::string map = PyTorchOf(image);
    Check(Contains(map, "SqueezeExcitation(squeeze=3, activation='relu', gate='sigmoid', bias=False)") &&
              Contains(map, "x = self.layer1(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.shape)\n") &&
              Contains(map, "nn.LazyBatchNorm2d(") && Contains(map, "nn.AdaptiveAvgPool2d(1)"),
          "Squeeze-Excitation on a feature map: its places are the steps, and a feature map comes out");
}

int main(int argc, char** argv) {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode == "--dump-bert-sequence" || mode == "--dump-bert-token") {
        spdlog::set_level(spdlog::level::off);
        CheckBertExport(mode == "--dump-bert-token", true);
        return g_failures == 0 ? 0 : 1;
    }
    if (mode == "--dump-index-select" || mode == "--dump-index-select-training" || mode == "--dump-index-select-mse") {
        spdlog::set_level(spdlog::level::off);
        using T = gui::NodeType;
        CheckIndexSelectExport(true, mode == "--dump-index-select-mse" ? T::MSELoss :
                                     mode == "--dump-index-select-training" ? T::CrossEntropyLoss : T::Output);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-attention-masks") {
        // Keep compiler diagnostics out of the Python source on redirected stdout.
        spdlog::set_level(spdlog::level::off);
        CheckAttentionMasks(true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-speaker-margin") {
        CheckSpeakerExport(true);
        return 0;
    }
    if (argc == 1) {
        auto graph = Mlp();
        auto& loss = graph.nodes.at(5);
        for (const auto type : {gui::NodeType::CrossEntropyLoss, gui::NodeType::NLLLoss}) {
            loss.type = type;
            std::string error;
            loss.parameters["ignore_index"] = " -007 ";
            const auto code = cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, cyxwiz::CodeFramework::PyTorch,
                                                            error);
            Check(error.empty() && Contains(code, "ignore_index=-7"),
                  "PyTorch exports decimal padding IDs as valid integer literals: " + error);
            loss.parameters["ignore_index"] = "0.5";
            const auto bad = cyxwiz::ExportGraphCodeChecked(graph.nodes, graph.links, cyxwiz::CodeFramework::PyTorch,
                                                           error);
            Check(bad.empty() && Contains(error, "ignore_index"), "PyTorch rejects a fractional padding ID");
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-focal") {
        CheckFocalExport(true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-optimizer-schedules") {
        CheckOptimizerSchedules(true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-optimizers") {
        CheckOptimizerExports(true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && (std::string(argv[1]) == "--dump-csv" || std::string(argv[1]) == "--dump-regression" ||
                      std::string(argv[1]) == "--dump-sgd")) {
        CheckCsvClassifier(true, std::string(argv[1]) == "--dump-regression", std::string(argv[1]) == "--dump-sgd");
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2) {
        for (const auto& [arg, loss] : std::vector<std::pair<std::string, gui::NodeType>>{
                 {"--dump-l1", gui::NodeType::L1Loss}, {"--dump-smooth_l1", gui::NodeType::SmoothL1Loss},
                 {"--dump-huber", gui::NodeType::HuberLoss}}) {
            if (arg == argv[1]) {
                CheckCsvClassifier(true, true, false, loss);
                return g_failures == 0 ? 0 : 1;
            }
        }
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-sequence") {
        auto plain = WithLastActivation(gui::NodeType::Softmax, gui::NodeType::CrossEntropyLoss, "3", false);
        for (const std::string name : {"plain", "lazy"}) {
            if (name == "lazy") plain.nodes.front().parameters.erase("shape");
            const auto py = cyxwiz::ExportGraphCode(plain.nodes, plain.links, cyxwiz::CodeFramework::PyCyxWiz).code;
            std::cout << "BEGIN " << name << "\n" << py << "\nEND " << name << "\n" << std::flush;
        }
        CheckAudioAndTokenExport(true);
        CheckSequenceTrainingExport(true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--dump-softmax") {
        CheckSequenceSoftmax(true);
        return g_failures == 0 ? 0 : 1;
    }
    std::cout << "test_code_export\n";
    try {
        CheckOptimizerExports(false);
        CheckOptimizerSchedules(false);
        CheckCsvClassifier(false);
        CheckCsvClassifier(false, true);
        CheckCsvClassifier(false, false, true);
        for (const auto type : {gui::NodeType::L1Loss, gui::NodeType::SmoothL1Loss, gui::NodeType::HuberLoss})
            CheckCsvClassifier(false, true, false, type);
        CheckSequenceSoftmax(false);
        CheckAudioAndTokenExport(false);
        CheckSequenceTrainingExport(false);
        CheckPReLUProperties();
        CheckPyTorch();
        CheckOtherFrameworks();
        CheckRefusals();
    CheckLoaderSettingsExport();
        CheckFocalExport(false);
        CheckRecurrentAndLoss();
        CheckRecurrentOnWindowRows();
        CheckAudioSteps();
        CheckBranchesAndImages();
        CheckWidthsAndNoModel();
        CheckBroadcastingAdd();
        CheckBertExport(false, false);
        CheckBertExport(true, false);
        CheckIndexSelectExport(false);
        CheckUnsqueeze();
        CheckPoolsAndUnwrittenLayers();
        CheckSequencePools();
        CheckAttentionMasks(false);
        CheckConv1DSection();
        CheckConv1DOnPaths();
        CheckSplitAndChainOnlyExports();
        CheckLeftOutActivation();
        CheckCyxTransformerDecoder();
        CheckNamedInputs();
        CheckNamedInputsFromRun();
        CheckMaskedTarget();
    CheckUnreadFeatureNode();
        CheckSeveralLosses();
        CheckLengthRegulatorExport();
        CheckMonotonicAlignmentExport();
        CheckDurationAverageExport();
        CheckNoiseRemovalExport();
        CheckSpeakerExport();
        CheckPaddedTargetOnSecondLoss();
        CheckSeveralLossesOutsideBranchForm();
        CheckOneLossWeight();
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << "\n";
        ++g_failures;
    }
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
