// The labels against the model's outputs when the graph compiles (TOFIX242
// 2.7c, TAB-03's compile side): what the run start refuses, said on the Data
// Input as soon as the compile can see what trains.
//
//   - a class label column of an in-memory table, read by the run's own label
//     pass over every row (label_policy.h): a fraction, or more different
//     values than the model's class outputs, is an Error;
//   - an image folder with more classes than the class outputs (two for BCE);
//   - a continuous loss on one label column against a wider output.
// A Parquet table and a graph whose steps run before the split are left to
// the run start (the compile does not see what trains). Never stricter than
// the run start: what the all-rows pass refuses, the split pass refuses too.
// Behaviour reference: PyTorch nn.CrossEntropyLoss "Target 3 is out of bounds"
// for a class past the outputs, as at run start (2.4b).

#include "../src/core/data_registry.h"
#include "../src/core/error_codes.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/label_policy.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/arrow_dataset.h"

#include <arrow/api.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <random>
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
    int head = -1;
    int next_node = 1, next_pin = 1, next_link = 1;

    int Add(gui::NodeType type, const std::string& name, std::map<std::string, std::string> params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (auto& [key, value] : params) node.parameters[key] = value;
        nodes.push_back(node);
        return node.id;
    }
    const gui::MLNode& Node(int id) const {
        for (const auto& node : nodes)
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

// Data Input -> [Row Filter] -> Data Split -> Data Loader -> Dense 8 -> ReLU
// -> head (units `outputs`) [-> Sigmoid] -> loss; the loader's labels -> the
// loss; loss -> Adam.
Graph MakeGraph(const std::string& dataset, const std::string& label, gui::NodeType loss, size_t outputs,
                bool step_before_split = false, const std::string& category = "tabular",
                gui::NodeType step = gui::NodeType::FilterRows) {
    Graph g;
    g.data = g.Add(gui::NodeType::DataInput, "Rows",
                   {{"dataset_name", dataset}, {"label_column", label}, {"file_category", category}});
    int before_split = g.data;
    if (step_before_split) {
        const int filter = step == gui::NodeType::FilterRows
                               ? g.Add(step, "Row Filter", {{"condition", "\"x0\" > -100"}})
                               : g.Add(step, "Step");
        g.Connect(g.data, filter);
        before_split = filter;
    }
    const int split = g.Add(gui::NodeType::DataSplit, "Split");
    const int loader = g.Add(gui::NodeType::DataLoader, "Loader", {{"batch_size", "4"}});
    g.Connect(before_split, split);
    g.Connect(split, loader);
    int last = loader;
    if (category == "image") {
        const int resize = g.Add(gui::NodeType::Resize, "Resize", {{"width", "8"}, {"height", "8"}});
        const int flatten = g.Add(gui::NodeType::Flatten, "Flatten");
        g.Connect(last, resize);
        g.Connect(resize, flatten);
        last = flatten;
    }
    const int hidden = g.Add(gui::NodeType::Dense, "Hidden", {{"units", "8"}});
    const int relu = g.Add(gui::NodeType::ReLU, "ReLU");
    g.head = g.Add(gui::NodeType::Dense, "Head", {{"units", std::to_string(outputs)}});
    g.Connect(last, hidden);
    g.Connect(hidden, relu);
    g.Connect(relu, g.head);
    last = g.head;
    if (loss == gui::NodeType::BCELoss) {
        const int sigmoid = g.Add(gui::NodeType::Sigmoid, "Sigmoid");
        g.Connect(last, sigmoid);
        last = sigmoid;
    }
    const int loss_node = g.Add(loss, "Loss");
    const int adam = g.Add(gui::NodeType::Adam, "Adam");
    g.Connect(last, loss_node, 0, 0);
    g.Connect(loader, loss_node, 1, 1);
    g.Connect(loss_node, adam, 0, 0);
    return g;
}

std::shared_ptr<arrow::Table> Table(const std::shared_ptr<arrow::Array>& labels) {
    arrow::FloatBuilder x0, x1;
    for (int64_t i = 0; i < labels->length(); ++i) {
        (void)x0.Append(static_cast<float>(i));
        (void)x1.Append(static_cast<float>(i % 3));
    }
    std::shared_ptr<arrow::Array> a, b;
    (void)x0.Finish(&a);
    (void)x1.Finish(&b);
    return arrow::Table::Make(
        arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                       arrow::field("y", labels->type())}),
        {a, b, labels});
}

std::shared_ptr<arrow::Array> Numbers(const std::vector<double>& values) {
    arrow::DoubleBuilder builder;
    (void)builder.AppendValues(values);
    std::shared_ptr<arrow::Array> out;
    (void)builder.Finish(&out);
    return out;
}

// 40 rows cycling over `values`.
std::shared_ptr<arrow::Array> Texts(const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    for (size_t i = 0; i < 40; ++i) (void)builder.Append(values[i % values.size()]);
    std::shared_ptr<arrow::Array> out;
    (void)builder.Finish(&out);
    return out;
}

// 40 rows cycling over `values`.
std::vector<double> Cycle(const std::vector<double>& values) {
    std::vector<double> out;
    for (size_t i = 0; i < 40; ++i) out.push_back(values[i % values.size()]);
    return out;
}

std::string IssuesText(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        text += "\n    " + std::string(issue.level == cyxwiz::IssueLevel::Error ? "Error" : "Other") + " [" +
                issue.node_name + "] " + issue.message + " " + issue.error_code;
    return text;
}

const cyxwiz::ValidationIssue* FindIssue(const cyxwiz::TrainingConfiguration& config, const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error && issue.message.find(words) != std::string::npos) return &issue;
    return nullptr;
}

void CheckTable(const std::string& what, const std::shared_ptr<arrow::Array>& labels, gui::NodeType loss,
                size_t outputs, const std::string& refusal_words) {
    const std::string name = "label_width_" + std::to_string(std::hash<std::string>{}(what));
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(Table(labels), name);
    const Graph g = MakeGraph(name, "y", loss, outputs);
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    const auto* issue = refusal_words.empty() ? nullptr : FindIssue(config, refusal_words);
    if (refusal_words.empty()) {
        bool label_error = false;
        for (const auto& i : config.issues)
            label_error = label_error || (i.level == cyxwiz::IssueLevel::Error &&
                                          i.error_code == std::string(cyxwiz::errors::Data::ClassLabelMismatch));
        Check(!label_error && config.is_valid, what + ": compiles" + IssuesText(config));
    } else {
        Check(issue && issue->node_id == g.data &&
                  issue->error_code == std::string(cyxwiz::errors::Data::ClassLabelMismatch),
              what + ": an Error on the Data Input naming '" + refusal_words + "'" + IssuesText(config));
    }
}

void CheckTables() {
    using T = gui::NodeType;
    CheckTable("a fraction on 3 outputs", Numbers(Cycle({0, 1, 1.9, 2})), T::CrossEntropyLoss, 3, "1.9");
    CheckTable("four values on 3 outputs", Numbers(Cycle({0, 1, 2, 3})), T::CrossEntropyLoss, 3,
               "more than 3 different values");
    CheckTable("four texts on 3 outputs", Texts({"a", "b", "c", "d", "a", "b", "c", "d"}), T::CrossEntropyLoss, 3,
               "more than 3 different values");
    CheckTable("four values on 3 outputs, NLL", Numbers(Cycle({0, 1, 2, 3})), T::NLLLoss, 3,
               "more than 3 different values");
    CheckTable("0..2 on 4 outputs", Numbers(Cycle({0, 1, 2})), T::CrossEntropyLoss, 4, "");
    CheckTable("1..3 on 3 outputs", Numbers(Cycle({1, 2, 3})), T::CrossEntropyLoss, 3, "");
    CheckTable("three texts on 3 outputs", Texts({"a", "b", "c", "a"}), T::CrossEntropyLoss, 3, "");
    CheckTable("three texts with BCE", Texts({"no", "yes", "maybe", "no"}), T::BCELoss, 1,
               "more than 2 different values");
    CheckTable("two texts with BCE", Texts({"no", "yes", "yes", "no"}), T::BCELoss, 1, "");

    // A continuous loss on one label column: the outputs must be 1.
    CheckTable("MSE on one column, one output", Numbers(Cycle({0.5, 1.5, 2.5})), T::MSELoss, 1, "");
    {
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(Table(Numbers(Cycle({0.5, 1.5, 2.5}))),
                                                           "label_width_mse");
        const Graph g = MakeGraph("label_width_mse", "y", T::MSELoss, 3);
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        const auto* issue = FindIssue(config, "set the last layer's units to 1");
        Check(issue && issue->node_id == g.head && issue->message.find("3 outputs") != std::string::npos,
              "Dense(3) -> MSE on one column: an Error on the last layer" + IssuesText(config));
    }
}

// What the compile cannot see is left to the run start.
void CheckNotScanned() {
    using T = gui::NodeType;
    // A Parquet table: no scan (reading it on every compile is I/O).
    const auto table = Table(Numbers(Cycle({0, 1, 1.9, 2})));
    auto arrow_dataset = cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "label_width_parquet_source");
    const auto path = std::filesystem::temp_directory_path() /
                      ("label_width_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       ".parquet");
    Check(arrow_dataset && arrow_dataset->ExportParquet(path.string()), "the Parquet file is written");
    auto parquet = cyxwiz::ParquetBackedDataset::Open(path.string(), "label_width_parquet");
    Check(parquet != nullptr, "the Parquet table opens");
    if (parquet) {
        cyxwiz::DataRegistry::Instance().RegisterParquetBacked("label_width_parquet", parquet);
        const Graph g = MakeGraph("label_width_parquet", "y", T::CrossEntropyLoss, 3);
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        Check(FindIssue(config, "1.9") == nullptr, "a Parquet table's labels are not read at compile" + IssuesText(config));
    }
    // A step before the split: the run start reads its result.
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, "label_width_stepped");
    const Graph g = MakeGraph("label_width_stepped", "y", T::CrossEntropyLoss, 3, /*step_before_split=*/true);
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Check(config.training_data_needs_pipeline_run, "the Row Filter runs before training" + IssuesText(config));
    Check(FindIssue(config, "1.9") == nullptr, "labels behind a step are not read at compile" + IssuesText(config));
    // A table operator before the split (it does not need the pipeline run's
    // flag): what trains is its result, so the source's labels are not read.
    const Graph tokenized = MakeGraph("label_width_stepped", "y", T::CrossEntropyLoss, 3, true, "tabular",
                                      T::TextTokenizer);
    const auto tokenized_config = cyxwiz::GraphCompiler{}.Compile(tokenized.nodes, tokenized.links, true);
    Check(FindIssue(tokenized_config, "1.9") == nullptr,
          "labels behind a table operator are not read at compile" + IssuesText(tokenized_config));
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

// An image folder's classes against the outputs.
void CheckImages() {
    using T = gui::NodeType;
    auto catalog = cyxwiz::GetGraphDatasetCatalog();
    const auto previous = catalog;
    catalog.is_kind = [](const std::string& name, cyxwiz::GraphDatasetKind kind) {
        return name == "label_width_images" && kind == cyxwiz::GraphDatasetKind::Image;
    };
    catalog.image_split = [](const std::string&, const cyxwiz::SampleSplitSettings&, const std::vector<std::string>&) {
        cyxwiz::ImageSplitCounts counts;
        counts.known = true;
        counts.class_names = {"cat", "dog", "fox"};
        counts.shown_names = counts.class_names;
        counts.images = 30;
        counts.parts = {24, 3, 3};
        counts.per_class = {{8, 1, 1}, {8, 1, 1}, {8, 1, 1}};
        return counts;
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string& name) { return name == "label_width_images"; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> { return category == "image"; };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "image") return cyxwiz::PreprocessingDomain::Image;
        return cyxwiz::PreprocessingDomain::Tabular;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    for (const auto& [outputs, loss, words] :
         std::vector<std::tuple<size_t, T, std::string>>{{2, T::CrossEntropyLoss, "3 classes"},
                                                         {3, T::CrossEntropyLoss, ""},
                                                         {4, T::CrossEntropyLoss, ""},
                                                         {1, T::BCELoss, "3 classes"}}) {
        const Graph g = MakeGraph("label_width_images", "", loss, outputs, false, "image");
        const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
        const std::string what = "a 3-class image folder on " + std::to_string(outputs) + " outputs";
        const auto* issue = FindIssue(config, "3 classes");
        if (words.empty()) {
            Check(issue == nullptr, what + ": no class refusal" + IssuesText(config));
        } else {
            Check(issue && issue->node_id == g.data, what + ": an Error on the Data Input" + IssuesText(config));
        }
    }
    cyxwiz::SetGraphDatasetCatalog(previous);
    cyxwiz::SetGraphCompilerDatasetHooks({});
}

// Never stricter than the run start: for random label sets and random parts,
// whenever the all-rows pass (the compile's) refuses, the pass over the parts
// (the run start's: Train makes the classes, Validation / Test are checked
// against them) refuses too.
void CheckNeverStricter() {
    std::mt19937 random(2027);
    size_t refused = 0, cases = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const size_t outputs = 2 + random() % 4;
        const size_t rows = 3 + random() % 12;
        std::vector<double> values;
        std::vector<int8_t> parts;
        const int kind = random() % 3;
        for (size_t r = 0; r < rows; ++r) {
            double v = static_cast<double>(static_cast<int>(random() % (outputs + 3)) - (kind == 1 ? 1 : 0));
            if (kind == 2 && random() % 10 == 0) v += 0.5;
            values.push_back(v);
            parts.push_back(static_cast<int8_t>(random() % 3));
        }
        const auto column = std::make_shared<arrow::ChunkedArray>(Numbers(values));
        const auto refuses = [&](const int8_t* p) {
            try {
                cyxwiz::LabelPass pass(cyxwiz::LabelMode::ClassIndex, "y", outputs);
                pass.Add(*column, p);
                (void)pass.Finish();
                return false;
            } catch (const std::exception&) {
                return true;
            }
        };
        ++cases;
        if (refuses(nullptr)) {
            ++refused;
            Check(refuses(parts.data()), "trial " + std::to_string(trial) + ": the compile refuses what the run start takes");
        }
    }
    Check(refused > 100, "the property saw refusals (" + std::to_string(refused) + " of " + std::to_string(cases) + ")");
}

}  // namespace

int main() {
    CheckTables();
    CheckNotScanned();
    CheckImages();
    CheckNeverStricter();
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "test_graph_compiler_label_width passed\n";
    return 0;
}
