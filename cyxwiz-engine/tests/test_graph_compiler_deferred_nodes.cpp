#include "../src/core/graph_compiler.h"
#include "../src/core/error_codes.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/data_registry.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/pipeline_runtime_capabilities.h"
#include "../src/gui/loaders/data_loader.h"

#include <core/arrow_dataset.h>
#include <core/parquet_backed_dataset.h>

#include <arrow/api.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::loaders {

DataLoader* GetByCategory(FileCategory) {
    return nullptr;
}

DataLoader* GetByRegisteredDataset(const std::string&) {
    return nullptr;
}

FileCategory FileCategoryFromString(const std::string&) {
    return FileCategory::Tabular;
}

} // namespace cyxwiz::loaders

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

gui::NodePin Pin(int id,
                 gui::PinType type,
                 const std::string& name,
                 bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

gui::MLNode Node(int id,
                 gui::NodeType type,
                 const std::string& name,
                 std::vector<gui::NodePin> inputs,
                 std::vector<gui::NodePin> outputs) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    return node;
}

gui::NodeLink Link(int id, int from_node, int from_pin, int to_node, int to_pin) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from_node;
    link.from_pin = from_pin;
    link.to_node = to_node;
    link.to_pin = to_pin;
    return link;
}

bool HasIssueText(const cyxwiz::TrainingConfiguration& config,
                  const std::string& text) {
    for (const auto& issue : config.issues) {
        if (issue.message.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool HasIssueText(const cyxwiz::TrainingConfiguration& config,
                  cyxwiz::IssueLevel level,
                  const std::string& text) {
    for (const auto& issue : config.issues) {
        if (issue.level == level &&
            issue.message.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool HasIssueCode(const cyxwiz::TrainingConfiguration& config,
                  const std::string& code) {
    for (const auto& issue : config.issues) {
        if (issue.error_code == code) {
            return true;
        }
    }
    return false;
}

bool AllIssuesHaveCodes(const cyxwiz::TrainingConfiguration& config) {
    for (const auto& issue : config.issues) {
        if (issue.error_code.empty()) {
            return false;
        }
    }
    return true;
}

bool HasMetricLearningBlocker(const cyxwiz::TrainingConfiguration& config,
                              const std::string& text) {
    for (const auto& blocker : config.metric_learning_graph.blockers) {
        if (blocker.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool HasPlanNode(const cyxwiz::CompiledGraphPlan& plan, int node_id) {
    for (const auto& node : plan.nodes) {
        if (node.node_id == node_id) {
            return true;
        }
    }
    return false;
}

bool HasPlanEdge(const cyxwiz::CompiledGraphPlan& plan,
                 int from_node,
                 int from_pin,
                 int to_node,
                 int to_pin) {
    for (const auto& edge : plan.edges) {
        if (edge.from_node_id == from_node &&
            edge.from_pin_id == from_pin &&
            edge.to_node_id == to_node &&
            edge.to_pin_id == to_pin) {
            return true;
        }
    }
    return false;
}

bool HasGraphOpId(const cyxwiz::TrainingConfiguration& config, int node_id) {
    for (int graph_op_node_id : config.graph_op_node_ids) {
        if (graph_op_node_id == node_id) {
            return true;
        }
    }
    return false;
}

const cyxwiz::BackendPlacementEntry* FindPlacement(
    const cyxwiz::TrainingConfiguration& config,
    int node_id) {
    for (const auto& placement : config.backend_placements) {
        if (placement.node_id == node_id) {
            return &placement;
        }
    }
    return nullptr;
}

// A step before the Data Split that learns from every row (K-Means here, behind
// another step) is warned with CW-C-0206 (TOFIX178 S0-g5). A Decision Tree in
// the same chain learns from the Train rows (TOFIX274 274.2a) and is not
// warned. Its own function: main's frame is near the stack limit.
void CheckEveryRowStepWarned(const gui::MLNode& source, const gui::MLNode& run_step,
                             const std::vector<gui::MLNode>& split_to_model) {
    auto train_rows = Node(
        69,
        gui::NodeType::DecisionTreeClassifier,
        "Tree",
        {Pin(6901, gui::PinType::Dataset, "Data", true)},
        {Pin(6902, gui::PinType::Dataset, "Predictions", false)});
    auto every_row = Node(
        68,
        gui::NodeType::KMeansCluster,
        "Group",
        {Pin(6801, gui::PinType::Dataset, "Data", true)},
        {Pin(6802, gui::PinType::Dataset, "Reduced", false)});
    std::vector<gui::MLNode> nodes = {source, run_step, train_rows, every_row};
    nodes.insert(nodes.end(), split_to_model.begin(), split_to_model.end());
    cyxwiz::GraphCompiler compiler;
    const auto config = compiler.Compile(nodes, {
        Link(1, 60, 6001, 66, 6601),
        Link(2, 66, 6602, 69, 6901),
        Link(9, 69, 6902, 68, 6801),
        Link(3, 68, 6802, 62, 6201),
        Link(4, 62, 6204, 63, 6301),
        Link(5, 63, 6302, 2, 201),
        Link(6, 2, 202, 14, 1401),
        Link(7, 63, 6303, 14, 1402),
        Link(8, 14, 1403, 5, 501)}, true);
    bool warned = false;
    bool tree_warned = false;
    for (const auto& issue : config.issues) {
        warned |= issue.level == cyxwiz::IssueLevel::Warning && issue.node_id == every_row.id &&
                  issue.error_code == std::string(cyxwiz::errors::Compiler::LearnsFromEveryRow) &&
                  issue.message.find("'Group' learns from every row before the Data Split") != std::string::npos;
        tree_warned |= issue.node_id == train_rows.id &&
                       issue.error_code == std::string(cyxwiz::errors::Compiler::LearnsFromEveryRow);
    }
    Check(warned, "K-Means behind another step before the Data Split is warned (CW-C-0206)");
    Check(!tree_warned, "a Decision Tree before the Data Split learns from the Train rows and is not warned");
}

// The Data Loader's Labels wired into a node of the model: the forward hands
// every data-step edge that does not end on the loss's targets the batch's
// features (GraphExecutableModel::Forward), so before this check such a layer
// compiled and read the features; a model given its labels would copy them.
// Refused naming the layer; Labels into the loss's targets, through a
// preprocessing step, or into a metric still compile. Its own function: main's
// frame is near the stack limit.
void CheckLabelsStayOutOfModel(const gui::MLNode& source, const gui::MLNode& split, const gui::MLNode& loader,
                               const gui::MLNode& dense, const gui::MLNode& loss, const gui::MLNode& optimizer) {
    const auto refused = [](const cyxwiz::TrainingConfiguration& config, int node_id) {
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error && issue.node_id == node_id &&
                issue.error_code == std::string(cyxwiz::errors::Compiler::InvalidConnectivity) &&
                issue.message.find("reads the labels ('Role-Aware Loader' Labels)") != std::string::npos)
                return true;
        return false;
    };
    const auto any_refused = [](const cyxwiz::TrainingConfiguration& config) {
        for (const auto& issue : config.issues)
            if (issue.message.find("reads the labels") != std::string::npos) return true;
        return false;
    };
    auto label_dense = Node(70, gui::NodeType::Dense, "Label Dense", {Pin(7001, gui::PinType::Tensor, "Input", true)},
                            {Pin(7002, gui::PinType::Tensor, "Output", false)});
    label_dense.parameters["units"] = "2";
    auto add = Node(71, gui::NodeType::Add, "Join", {Pin(7101, gui::PinType::Tensor, "Input 1", true),
                                                     Pin(7102, gui::PinType::Tensor, "Input 2", true)},
                    {Pin(7103, gui::PinType::Tensor, "Output", false)});
    auto one_hot = Node(72, gui::NodeType::OneHotEncode, "One Hot", {Pin(7201, gui::PinType::Labels, "Labels", true)},
                        {Pin(7202, gui::PinType::Tensor, "OneHot", false)});
    cyxwiz::GraphCompiler compiler;
    const std::vector<gui::NodeLink> chain = {Link(1, 60, 6001, 62, 6201), Link(2, 62, 6204, 63, 6301),
                                              Link(3, 63, 6302, 2, 201), Link(8, 14, 1403, 5, 501)};

    // Labels -> Dense, joined with the features' Dense, into the loss.
    auto links = chain;
    links.push_back(Link(4, 63, 6303, 70, 7001));
    links.push_back(Link(5, 2, 202, 71, 7101));
    links.push_back(Link(6, 70, 7002, 71, 7102));
    links.push_back(Link(7, 71, 7103, 14, 1401));
    links.push_back(Link(9, 63, 6303, 14, 1402));
    auto config = compiler.Compile({source, split, loader, dense, label_dense, add, loss, optimizer}, links, true);
    Check(!config.is_valid && refused(config, label_dense.id),
          "the Loader's Labels into a Dense are refused naming it");

    // Labels into the Add itself (a merge of the model).
    links = chain;
    links.push_back(Link(5, 2, 202, 71, 7101));
    links.push_back(Link(6, 63, 6303, 71, 7102));
    links.push_back(Link(7, 71, 7103, 14, 1401));
    links.push_back(Link(9, 63, 6303, 14, 1402));
    config = compiler.Compile({source, split, loader, dense, add, loss, optimizer}, links, true);
    Check(!config.is_valid && refused(config, add.id), "the Loader's Labels into an Add are refused naming it");

    // Labels through a preprocessing step into a Dense: still the labels.
    links = chain;
    links.push_back(Link(4, 63, 6303, 72, 7201));
    links.push_back(Link(5, 72, 7202, 70, 7001));
    links.push_back(Link(6, 2, 202, 71, 7101));
    links.push_back(Link(7, 70, 7002, 71, 7102));
    links.push_back(Link(10, 71, 7103, 14, 1401));
    links.push_back(Link(9, 63, 6303, 14, 1402));
    config = compiler.Compile({source, split, loader, dense, one_hot, label_dense, add, loss, optimizer}, links, true);
    Check(refused(config, label_dense.id), "Labels through One Hot Encode into a Dense are refused naming the Dense");

    // Labels into the loss's targets, directly and through One Hot Encode: no refusal.
    links = chain;
    links.push_back(Link(4, 2, 202, 14, 1401));
    links.push_back(Link(9, 63, 6303, 14, 1402));
    config = compiler.Compile({source, split, loader, dense, loss, optimizer}, links, true);
    Check(!any_refused(config), "Labels into the loss's targets are not refused");
    links = chain;
    links.push_back(Link(4, 2, 202, 14, 1401));
    links.push_back(Link(5, 63, 6303, 72, 7201));
    links.push_back(Link(9, 72, 7202, 14, 1402));
    config = compiler.Compile({source, split, loader, dense, one_hot, loss, optimizer}, links, true);
    Check(!any_refused(config), "Labels through One Hot Encode into the loss's targets are not refused");
}

// A label the steps make (a SQL / Rename before the Split): not in the
// source, so it is a warning checked when they run (TOFIX178 S0-e). Its own
// function: main's frame is near the stack limit.
void CheckLabelMadeBySteps(const gui::MLNode& source,
                           const std::vector<gui::MLNode>& steps_to_model,
                           const std::vector<gui::MLNode>& plain_to_model,
                           const std::vector<gui::NodeLink>& run_links,
                           const std::vector<gui::NodeLink>& plain_links) {
    cyxwiz::GraphCompiler compiler;
    auto labelled = source;
    labelled.parameters["dataset_name"] = "compiler_schema_contract";
    labelled.parameters["file_category"] = "tabular";
    labelled.parameters["label_column"] = "species";
    std::vector<gui::MLNode> nodes{labelled};
    nodes.insert(nodes.end(), steps_to_model.begin(), steps_to_model.end());
    auto config = compiler.Compile(nodes, run_links, true);
    Check(config.is_valid, "a label the steps make compiles: " + config.error_message);
    Check(HasIssueText(config, cyxwiz::IssueLevel::Warning, "the steps before the Data Split must make it"),
          "the missing source label is a warning naming who must make it");
    Check(config.dataset_roles.train.label_column == "species" && config.target.primary_column == "species",
          "training looks for the requested label on the steps' result");
    // The Data Split's Label column wins over the Data Input's.
    auto source_label = labelled;
    source_label.parameters["label_column"] = "class";
    nodes = {source_label};
    nodes.insert(nodes.end(), steps_to_model.begin(), steps_to_model.end());
    for (auto& node : nodes)
        if (node.type == gui::NodeType::DataSplit) node.parameters["label_column"] = "species";
    config = compiler.Compile(nodes, run_links, true);
    Check(config.is_valid && config.dataset_roles.train.label_column == "species",
          "the Split's label column is the label: " + config.dataset_roles.train.label_column);

    nodes = {labelled};
    nodes.insert(nodes.end(), plain_to_model.begin(), plain_to_model.end());
    config = compiler.Compile(nodes, plain_links, true);
    Check(!HasIssueText(config, cyxwiz::IssueLevel::Warning, "the steps before the Data Split must make it") &&
              HasIssueText(config, "is not present in registered dataset"),
          "without a pipeline-run step a missing label is reported as before");
}

// A Weight column weighs no rows yet (TOFIX242 2.1g): Compile warns, on the
// Data Input, naming the column; an ID column (also kept out) is not warned.
// Its own function: main's frame is near the stack limit.
// No layer guesses a label by a column's name (TOFIX242 2.3c, Q8 / Q12).
// `unlabelled`: a Data Input whose Label column is "(none)" (an empty
// label_column) over a table with a `class` column. With a loss on the graph
// the compile stops and names the fix (it once took `class`, with a note);
// with no loss nothing needs a label, and none is taken. Its own function:
// main's frame is near the stack limit.
void CheckNoLabelIsNoLabel(const gui::MLNode& unlabelled, const gui::MLNode& dense, const gui::MLNode& loss,
                           const gui::MLNode& optimizer, const std::vector<gui::NodeLink>& links) {
    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile({unlabelled, dense, loss, optimizer}, links, true);
    Check(!config.is_valid && HasIssueCode(config, cyxwiz::errors::Data::RequiredLabelColumnMissing),
          "a loss with Label (none) is a compile error, though the table has a `class` column");
    Check(config.dataset_roles.train.label_column.empty() &&
              config.target.origin != cyxwiz::TargetOrigin::DatasetColumn && config.target.primary_column.empty(),
          "the `class` column is not taken as the label: '" + config.dataset_roles.train.label_column + "'");
    Check(HasIssueText(config, cyxwiz::IssueLevel::Error, "pick a Label column on the Data Input") &&
              HasIssueText(config, cyxwiz::IssueLevel::Error, "Data Split"),
          "the error names the fix: a Label column on the Data Input or the Data Split");
    Check(!HasIssueText(config, "Auto-resolved label column"), "no label is resolved by its name");

    // The same input with no loss: nothing needs a label.
    const std::vector<gui::NodeLink> to_dense = {links.front()};
    const auto no_loss = compiler.Compile({unlabelled, dense}, to_dense, true);
    Check(!no_loss.target.required_by_objective &&
              !HasIssueCode(no_loss, cyxwiz::errors::Data::RequiredLabelColumnMissing),
          "without a loss, Label (none) is not an error");
    Check(no_loss.dataset_roles.train.label_column.empty() && no_loss.target.primary_column.empty() &&
              !HasIssueText(no_loss, "Auto-resolved label column"),
          "without a loss the graph has no label: '" + no_loss.dataset_roles.train.label_column + "'");
}

void CheckWeightColumnWarned(const gui::MLNode& source, const std::vector<gui::MLNode>& to_model,
                             const std::vector<gui::NodeLink>& links) {
    cyxwiz::GraphCompiler compiler;
    const auto compile = [&](const std::string& roles) {
        auto data = source;
        data.parameters["column_roles"] = roles;
        std::vector<gui::MLNode> nodes{data};
        nodes.insert(nodes.end(), to_model.begin(), to_model.end());
        return compiler.Compile(nodes, links, true);
    };
    auto config = compile(R"({"sensor_b": "weight"})");
    bool warned = false;
    for (const auto& issue : config.issues)
        warned |= issue.level == cyxwiz::IssueLevel::Warning && issue.node_id == source.id &&
                  issue.error_code == std::string(cyxwiz::errors::Compiler::WeightColumnUnused) &&
                  issue.message.find("The Weight column 'sensor_b' is not used in training yet") != std::string::npos;
    Check(warned, "a Weight column is warned as not used in training yet (CW-C-0208)");
    Check(config.is_valid && config.input_size == 1, "a Weight column still compiles, kept out of the features");
    config = compile(R"({"sensor_b": "id"})");
    Check(config.is_valid && !HasIssueCode(config, cyxwiz::errors::Compiler::WeightColumnUnused),
          "an ID column is kept out without the Weight warning");
}

// A series with only its date and its value (the airline starter: Month,
// Passengers): the Time Series Window builds the features from the value, so
// the tabular "no numeric feature columns" check must not refuse it; the same
// source straight into a model, with no window, still is. Its own function:
// main's frame is near the stack limit.
void CheckWindowedSeriesWithoutFeatureColumns(std::vector<gui::MLNode> forecast_nodes,
                                              const std::vector<gui::NodeLink>& forecast_links) {
    arrow::StringBuilder month_builder;
    arrow::FloatBuilder passengers_builder;
    for (int row = 0; row < 48; ++row) {
        (void)month_builder.Append("19" + std::to_string(49 + row / 12) + "-" + std::to_string(1 + row % 12));
        (void)passengers_builder.Append(static_cast<float>(100 + row));
    }
    std::shared_ptr<arrow::Array> month, passengers;
    Check(month_builder.Finish(&month).ok() && passengers_builder.Finish(&passengers).ok(), "month series builds");
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        arrow::Table::Make(arrow::schema({arrow::field("Month", arrow::utf8()), arrow::field("Passengers", arrow::float32())}),
                           {month, passengers}),
        "compiler_month_series");
    forecast_nodes[0].parameters["dataset_name"] = "compiler_month_series";
    forecast_nodes[0].parameters["label_column"] = "Passengers";
    forecast_nodes[1].parameters["value_col"] = "Passengers";
    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(forecast_nodes, forecast_links, true);
    Check(!HasIssueText(config, "has no numeric feature columns"),
          "a windowed date + value series is not refused for lacking feature columns");
    Check(config.is_time_series && config.input_shape == std::vector<size_t>{2},
          "the window's input width is the model's input width");

    // No window: Data Input -> Loader (the window's links bypassed).
    std::vector<gui::MLNode> plain;
    for (const auto& node : forecast_nodes)
        if (node.type != gui::NodeType::TimeSeriesWindow) plain.push_back(node);
    std::vector<gui::NodeLink> plain_links;
    for (const auto& link : forecast_links) {
        if (link.from_node == forecast_nodes[1].id) continue;
        auto copy = link;
        if (copy.to_node == forecast_nodes[1].id) {
            copy.to_node = forecast_nodes[2].id;
            copy.to_pin = forecast_nodes[2].inputs.at(0).id;
        }
        plain_links.push_back(copy);
    }
    config = compiler.Compile(plain, plain_links, true);
    Check(HasIssueText(config, "has no numeric feature columns"),
          "the same source without a window is still refused for lacking feature columns");
}

} // namespace

int main() {
    {
        // Project-relative files a compiled graph names become absolute under
        // the project (the live compile's parameter count reads the Embedding's
        // saved vectors through this, as Train does); absolute ones stay.
        cyxwiz::TrainingConfiguration config;
        cyxwiz::CompiledLayer embedding;
        embedding.parameters["weights_file"] = "artifacts/word_embeddings/vectors.vec";
        // Absolute where the test runs: a drive's path is relative on Linux.
        const std::string root = (std::filesystem::current_path().root_path() / "project").generic_string();
        const std::string elsewhere = (std::filesystem::current_path().root_path() / "data" / "v.vec").generic_string();
        cyxwiz::CompiledLayer absolute;
        absolute.parameters["embedding_weights_file"] = elsewhere;
        config.layers = {embedding, absolute};
        config.initialize_from_checkpoint = "checkpoints/best.cyxmodel";
        config.embedding_output = true;
        config.embedding_output_path = "exports/embeddings.parquet";
        cyxwiz::ResolveProjectRelativePaths(config, root);
        const auto expect = [&root](const std::string& relative) {
            return (std::filesystem::path(root) / relative).lexically_normal().string();
        };
        Check(config.layers[0].parameters["weights_file"] == expect("artifacts/word_embeddings/vectors.vec") &&
                  config.layers[1].parameters["embedding_weights_file"] == elsewhere &&
                  config.initialize_from_checkpoint == expect("checkpoints/best.cyxmodel") &&
                  config.embedding_output_path == expect("exports/embeddings.parquet"),
              "project-relative files resolve under the project");
        cyxwiz::TrainingConfiguration untouched = config;
        untouched.initialize_from_checkpoint = "relative.cyxmodel";
        cyxwiz::ResolveProjectRelativePaths(untouched, "");
        Check(untouched.initialize_from_checkpoint == "relative.cyxmodel", "no project: paths unchanged");
    }
    {
        cyxwiz::GraphCompiler compiler;
        const auto empty_config = compiler.Compile({}, {}, true);
        Check(!empty_config.is_valid,
              "empty graph should fail compile");
        Check(HasIssueCode(empty_config,
                           cyxwiz::errors::Compiler::MissingTrainingPathNode),
              "empty graph should expose stable missing-training-path code");
        Check(AllIssuesHaveCodes(empty_config),
              "empty graph compile should code every issue");
    }

    auto data = Node(1,
                     gui::NodeType::DataInput,
                     "Data",
                     {},
                     {Pin(101, gui::PinType::Tensor, "Data", false),
                      Pin(102, gui::PinType::Labels, "Labels", false)});
    data.parameters["dataset_name"] = "deferred_guard_dataset";

    auto dev_data = Node(6, gui::NodeType::DataInput, "Development Data", {}, {});
    dev_data.parameters["dataset_name"] = "deferred_guard_dev";
    dev_data.parameters["dataset_role"] = "dev";

    auto test_data = Node(7, gui::NodeType::DataInput, "Test Data", {}, {});
    test_data.parameters["dataset_name"] = "deferred_guard_test";
    test_data.parameters["dataset_role"] = "test";

    auto dense = Node(2,
                      gui::NodeType::Dense,
                      "Dense",
                      {Pin(201, gui::PinType::Tensor, "Input", true)},
                      {Pin(202, gui::PinType::Tensor, "Output", false)});
    dense.parameters["units"] = "2";

    // A node that is still a template (Lambda); Tensor Batch MatMul was the
    // example until it was implemented (TOFIX140 Group C).
    auto batch_matmul = Node(3,
                             gui::NodeType::Lambda,
                             "Deferred Lambda",
                             {Pin(301, gui::PinType::Tensor, "A", true),
                              Pin(302, gui::PinType::Tensor, "B", true)},
                             {Pin(303, gui::PinType::Tensor, "Output", false)});

    auto loss = Node(4,
                     gui::NodeType::MSELoss,
                     "Loss",
                     {Pin(401, gui::PinType::Tensor, "Predictions", true),
                      Pin(402, gui::PinType::Labels, "Targets", true)},
                     {Pin(403, gui::PinType::Loss, "Loss", false)});

    auto optimizer = Node(5,
                          gui::NodeType::Adam,
                          "Adam",
                          {Pin(501, gui::PinType::Loss, "Loss", true)},
                          {});

    // Reuse the graph fixture to qualify spatial shape inference and the
    // compile-time diagnostics of the implemented spatial layers.
    {
        cyxwiz::GraphCompiler spatial_compiler;
        auto spatial_data = data;
        spatial_data.parameters["shape"] = "[2,3,8]";
        auto spatial = dense;
        spatial.name = "Spatial Contract";
        const std::vector<gui::NodeLink> spatial_links = {
            Link(1, 1, 101, 2, 201), Link(2, 2, 202, 4, 401),
            Link(3, 1, 102, 4, 402), Link(4, 4, 403, 5, 501)};
        for (auto type : {gui::NodeType::Upsample, gui::NodeType::PixelShuffle}) {
            spatial.type = type;
            const char* key = type == gui::NodeType::Upsample
                ? "scale_factor" : "upscale_factor";
            spatial.parameters = {{key, "2"}, {"mode", "1"}};
            auto compiled = spatial_compiler.Compile(
                {spatial_data, spatial, loss, optimizer}, spatial_links, true);
            // Upsample and PixelShuffle train in Studio since TOFIX140 A1
            // (c5433f95), so the spatial graph compiles.
            Check(compiled.is_valid && !HasIssueCode(compiled,
                      cyxwiz::errors::Compiler::UnsupportedTrainingNode),
                  "implemented spatial layers must compile for Studio training");
            Check(compiled.layers.size() == 1 &&
                      compiled.layers[0].input_shape == std::vector<size_t>{2, 3, 8} &&
                      compiled.layers[0].output_shape == std::vector<size_t>{4, 6,
                          type == gui::NodeType::Upsample ? size_t{8} : size_t{2}} &&
                      compiled.layers[0].scale_factor == 2,
                  "compiler should preserve exact per-sample spatial geometry");
            Check(!HasIssueCode(compiled, cyxwiz::errors::Compiler::TensorShapeMismatch),
                  "valid spatial geometry must not report a shape mismatch");
            for (const std::string value : {"", "2junk", "0", "-1", "1048577"}) {
                spatial.parameters[key] = value;
                compiled = spatial_compiler.Compile(
                    {spatial_data, spatial, loss, optimizer}, spatial_links, true);
                Check(HasIssueCode(compiled, cyxwiz::errors::Compiler::InvalidParameter) &&
                          HasIssueText(compiled, key),
                      "spatial malformed parameters should produce coded diagnostics");
            }
            spatial.parameters[key] = "2";
            auto invalid_data = spatial_data;
            invalid_data.parameters["shape"] = "[2,3]";
            compiled = spatial_compiler.Compile(
                {invalid_data, spatial, loss, optimizer}, spatial_links, true);
            Check(HasIssueCode(compiled, cyxwiz::errors::Compiler::TensorShapeMismatch),
                  "spatial input requires exactly three sample axes");
        }
        spatial.parameters = {{"upscale_factor", "3"}};
        const auto invalid_channels = spatial_compiler.Compile(
            {spatial_data, spatial, loss, optimizer}, spatial_links, true);
        Check(HasIssueCode(invalid_channels, cyxwiz::errors::Compiler::TensorShapeMismatch) &&
                  HasIssueText(invalid_channels, "divisible"),
              "PixelShuffle invalid channel factor must fail at compile time");
    }

    std::vector<gui::MLNode> nodes = {data, dev_data, test_data, dense, batch_matmul, loss, optimizer};
    std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 3, 301),
        Link(3, 2, 202, 3, 302),
        Link(4, 3, 303, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(nodes, links, true);

    Check(config.dataset_roles.train.dataset_name == "deferred_guard_dataset",
          "the selected DataInput must resolve as the Train dataset role");
    Check(config.dataset_roles.train.source_node_id == 1,
          "the Train dataset role must retain its source node id");
    Check(config.dataset_roles.train.externally_supplied,
          "the connected physical Train source must retain external origin");
    Check(!config.dataset_roles.dev.IsSupplied() &&
              !config.dataset_roles.test.IsSupplied(),
          "disconnected legacy role hints must not affect resolved partitions");

    Check(!config.is_valid, "training path with template Lambda must be invalid");
    Check(HasIssueText(config, "template/deferred"),
          "compile should report template/deferred status");
    Check(HasIssueText(config, "Deferred Lambda"),
          "compile issue should name the deferred node");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::UnsupportedTrainingNode),
          "selected deferred training node should expose unsupported-node code");
    Check(AllIssuesHaveCodes(config),
          "deferred-node compile should code every issue");

    auto side_dot = batch_matmul;
    side_dot.id = 6;
    side_dot.name = "Disconnected Deferred Lambda";
    side_dot.inputs = {Pin(601, gui::PinType::Tensor, "A", true),
                       Pin(602, gui::PinType::Tensor, "B", true)};
    side_dot.outputs = {Pin(603, gui::PinType::Tensor, "Output", false)};

    auto side_output = Node(7,
                            gui::NodeType::Output,
                            "Side Output",
                            {Pin(701, gui::PinType::Tensor, "Input", true)},
                            {});

    nodes = {data, dense, loss, optimizer, side_dot, side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 2, 202, 6, 601),
        Link(6, 2, 202, 6, 602),
        Link(7, 6, 603, 7, 701),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "deferred node outside selected training path should not block compile");
    Check(AllIssuesHaveCodes(config),
          "valid compile warnings should still carry codes");
    Check(!HasIssueText(config, "Disconnected Deferred Lambda"),
          "compile should not report side deferred node");
    Check(config.layers.size() == 1,
          "linear selected path should still compile one sequential layer");

    auto sparse_count = Node(
        8,
        gui::NodeType::CountVectorizer,
        "Sparse Count Vectorizer",
        {Pin(801, gui::PinType::Dataset, "Text", true)},
        {Pin(802, gui::PinType::Dataset, "Vectors", false)});
    sparse_count.parameters = {
        {"text_col", "text"},
        {"label_col", "label"},
        {"max_features", "64"},
        {"norm", "none"},
        {"stop_words", "none"},
        {"output_format", "sparse"},
    };
    auto sparse_nodes = std::vector<gui::MLNode>{
        data, sparse_count, dense, loss, optimizer};
    auto sparse_links = std::vector<gui::NodeLink>{
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 2, 201),
        Link(3, 2, 202, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };
    auto sparse_config = compiler.Compile(sparse_nodes, sparse_links, true);
    Check(sparse_config.is_valid,
          "final sparse vectorizer feeding Dense should compile");
    Check(sparse_config.input_size == 64 &&
              sparse_config.input_shape == std::vector<size_t>({64}),
          "sparse vectorizer max_features should define the compiled input width");
    Check(!HasIssueText(sparse_config, "Set its Output format to Sparse"),
          "a sparse vectorizer should not be told to switch to sparse");

    // A wide dense vectorizer on a sparse-eligible path gets a suggestion.
    auto wide_dense = sparse_count;
    wide_dense.parameters["output_format"] = "dense";
    wide_dense.parameters["max_features"] = "8000";
    auto wide_nodes = std::vector<gui::MLNode>{
        data, wide_dense, dense, loss, optimizer};
    auto wide_config = compiler.Compile(wide_nodes, sparse_links, true);
    Check(HasIssueText(wide_config, "Set its Output format to Sparse"),
          "a wide dense vectorizer feeding Dense should suggest sparse output");

    auto narrow_dense = wide_dense;
    narrow_dense.parameters["max_features"] = "64";
    auto narrow_nodes = std::vector<gui::MLNode>{
        data, narrow_dense, dense, loss, optimizer};
    auto narrow_config = compiler.Compile(narrow_nodes, sparse_links, true);
    Check(!HasIssueText(narrow_config, "Set its Output format to Sparse"),
          "a narrow dense vectorizer should not get the sparse suggestion");

    auto embedding = Node(
        9,
        gui::NodeType::Embedding,
        "Embedding",
        {Pin(901, gui::PinType::Tensor, "Input", true)},
        {Pin(902, gui::PinType::Tensor, "Output", false)});
    embedding.parameters = {
        {"num_embeddings", "128"}, {"embedding_dim", "16"}};
    auto embedding_nodes = std::vector<gui::MLNode>{
        data, sparse_count, embedding, dense, loss, optimizer};
    auto embedding_links = std::vector<gui::NodeLink>{
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 9, 901),
        Link(3, 9, 902, 2, 201),
        Link(4, 2, 202, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };
    auto embedding_config =
        compiler.Compile(embedding_nodes, embedding_links, true);
    Check(!embedding_config.is_valid &&
              HasIssueText(embedding_config,
                           "require Dense as the first model layer"),
          "sparse feature path must reject a non-Dense first model layer");

    auto tokenizer = Node(
        10,
        gui::NodeType::TextTokenizer,
        "Downstream Tokenizer",
        {Pin(1001, gui::PinType::Dataset, "Text", true)},
        {Pin(1002, gui::PinType::Dataset, "Tokens", false)});
    tokenizer.parameters = {{"text_col", "text"}, {"max_length", "16"}};
    auto downstream_nodes = std::vector<gui::MLNode>{
        data, sparse_count, tokenizer, dense, loss, optimizer};
    auto downstream_links = std::vector<gui::NodeLink>{
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 10, 1001),
        Link(3, 10, 1002, 2, 201),
        Link(4, 2, 202, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };
    auto downstream_config =
        compiler.Compile(downstream_nodes, downstream_links, true);
    Check(!downstream_config.is_valid &&
              HasIssueText(downstream_config,
                           "must be the final preprocessing output"),
          "sparse output must reject downstream Arrow materializers at compile time");

    // A Text Tokenizer's token table is padded at the end with its pad_value:
    // the run counts each row's real tokens from it (TOFIX242 2.5d). Its
    // causal windows are batched as sequences, which count their own.
    auto padded_tokenizer = tokenizer;
    padded_tokenizer.parameters["pad_value"] = "3";
    const std::vector<gui::NodeLink> tokenizer_links = {
        Link(1, 1, 101, 10, 1001), Link(3, 10, 1002, 2, 201), Link(4, 2, 202, 4, 401),
        Link(5, 1, 102, 4, 402),   Link(6, 4, 403, 5, 501),
    };
    const auto token_config =
        compiler.Compile({data, padded_tokenizer, dense, loss, optimizer}, tokenizer_links, true);
    Check(token_config.token_padding && token_config.token_padding->pad_id == 3,
          "a Text Tokenizer's table gives the run its pad id (3) for the rows' lengths");
    padded_tokenizer.parameters["output_mode"] = "causal_windows";
    const auto window_config =
        compiler.Compile({data, padded_tokenizer, dense, loss, optimizer}, tokenizer_links, true);
    Check(!window_config.token_padding, "a Text Tokenizer's causal windows give no table pad id");
    const auto plain_config = compiler.Compile({data, dense, loss, optimizer}, {
        Link(3, 1, 101, 2, 201), Link(4, 2, 202, 4, 401), Link(5, 1, 102, 4, 402), Link(6, 4, 403, 5, 501)}, true);
    Check(!plain_config.token_padding, "a graph without a tokenizer has no token padding");

    // Truncated SVD reads the sparse features and gives dense columns
    // (TOFIX129 D9): the path after it is a table, not a sparse batch.
    auto lsa = Node(11,
                    gui::NodeType::TruncatedSVD,
                    "LSA",
                    {Pin(1101, gui::PinType::Dataset, "Data", true)},
                    {Pin(1102, gui::PinType::Dataset, "Transformed", false)});
    lsa.parameters = {{"n_components", "4"}};
    auto lsa_nodes = std::vector<gui::MLNode>{data, sparse_count, lsa, dense, loss, optimizer};
    auto lsa_links = std::vector<gui::NodeLink>{
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 11, 1101),
        Link(3, 11, 1102, 2, 201),
        Link(4, 2, 202, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };
    const auto lsa_config = compiler.Compile(lsa_nodes, lsa_links, true);
    Check(!HasIssueText(lsa_config, "must be the final preprocessing output"),
          "Truncated SVD after a sparse vectorizer is not a downstream Arrow step on sparse features");
    // Only when it reads the vectorizer itself: a step between gets the sparse columns.
    auto scaler = Node(12,
                       gui::NodeType::StandardScaler,
                       "Scale",
                       {Pin(1201, gui::PinType::Dataset, "Data", true)},
                       {Pin(1202, gui::PinType::Dataset, "Scaled", false)});
    auto between_nodes = std::vector<gui::MLNode>{data, sparse_count, scaler, lsa, dense, loss, optimizer};
    auto between_links = std::vector<gui::NodeLink>{
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 12, 1201),
        Link(7, 12, 1202, 11, 1101),
        Link(3, 11, 1102, 2, 201),
        Link(4, 2, 202, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };
    const auto between_config = compiler.Compile(between_nodes, between_links, true);
    Check(HasIssueText(between_config, "must be the final preprocessing output"),
          "a step between a sparse vectorizer and Truncated SVD still reads sparse features");

    auto sparse_sequence_data = data;
    sparse_sequence_data.parameters["token_column"] = "tokens";
    auto sparse_sequence_nodes = sparse_nodes;
    sparse_sequence_nodes.front() = sparse_sequence_data;
    auto sparse_sequence_config =
        compiler.Compile(sparse_sequence_nodes, sparse_links, true);
    Check(!sparse_sequence_config.is_valid &&
              HasIssueText(sparse_sequence_config,
                           "supports only non-sequence tabular batches"),
          "sparse feature path must reject sequence batch contracts");

    auto disconnected_sparse = sparse_count;
    disconnected_sparse.inputs.clear();
    disconnected_sparse.outputs.clear();
    auto disconnected_sparse_nodes = std::vector<gui::MLNode>{
        data, dense, loss, optimizer, disconnected_sparse};
    auto disconnected_sparse_links = std::vector<gui::NodeLink>{
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };
    auto disconnected_sparse_config = compiler.Compile(
        disconnected_sparse_nodes, disconnected_sparse_links, true);
    Check(disconnected_sparse_config.is_valid &&
              !HasIssueText(disconnected_sparse_config, "Sparse feature"),
          "disconnected sparse vectorizer must not affect the selected training path");

    // Data Input only loads text (TOFIX129 B-8): text that reaches the model
    // with nothing turning it into numbers is refused, with its own code.
    // The Engine's loaders map a category to its domain; here text, image, audio.
    const auto saved_hooks = cyxwiz::GetGraphCompilerDatasetHooks();
    auto text_hooks = saved_hooks;
    text_hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "text") return cyxwiz::PreprocessingDomain::Text;
        if (category == "image") return cyxwiz::PreprocessingDomain::Image;
        if (category == "audio") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(text_hooks);
    auto text_data = data;
    text_data.parameters["file_category"] = "text";
    text_data.parameters["text_column"] = "text";
    const auto raw_text_config = compiler.Compile(
        {text_data, dense, loss, optimizer},
        {Link(1, 1, 101, 2, 201), Link(2, 2, 202, 4, 401), Link(3, 1, 102, 4, 402), Link(4, 4, 403, 5, 501)},
        true);
    Check(!raw_text_config.is_valid && HasIssueCode(raw_text_config, cyxwiz::errors::Compiler::TextNotTokenized),
          "text straight into Dense must be refused with CW-C-0203");
    auto text_tokenizer = tokenizer;
    text_tokenizer.parameters = {{"text_col", "text"}, {"max_length", "16"}};
    const auto tokenized_config = compiler.Compile(
        {text_data, text_tokenizer, dense, loss, optimizer},
        {Link(1, 1, 101, 10, 1001), Link(2, 10, 1002, 2, 201), Link(3, 2, 202, 4, 401), Link(4, 1, 102, 4, 402),
         Link(5, 4, 403, 5, 501)},
        true);
    Check(!HasIssueCode(tokenized_config, cyxwiz::errors::Compiler::TextNotTokenized),
          "a Text Tokenizer on the path turns the text into numbers");

    // Images need a Resize on the path, audio a feature node (TOFIX129 B-9).
    auto image_data = data;
    image_data.parameters["file_category"] = "image";
    const auto unresized = compiler.Compile(
        {image_data, dense, loss, optimizer},
        {Link(1, 1, 101, 2, 201), Link(2, 2, 202, 4, 401), Link(3, 1, 102, 4, 402), Link(4, 4, 403, 5, 501)},
        true);
    Check(HasIssueCode(unresized, cyxwiz::errors::Compiler::ImageNotResized),
          "images without a Resize must be refused with CW-C-0204");
    auto image_resize = Node(11, gui::NodeType::Resize, "Resize", {Pin(1101, gui::PinType::Tensor, "Input", true)},
                       {Pin(1102, gui::PinType::Tensor, "Output", false)});
    image_resize.parameters = {{"width", "8"}, {"height", "8"}};
    const auto resized = compiler.Compile(
        {image_data, image_resize, dense, loss, optimizer},
        {Link(1, 1, 101, 11, 1101), Link(2, 11, 1102, 2, 201), Link(3, 2, 202, 4, 401), Link(4, 1, 102, 4, 402),
         Link(5, 4, 403, 5, 501)},
        true);
    Check(!HasIssueCode(resized, cyxwiz::errors::Compiler::ImageNotResized), "a Resize on the path sets the size");
    auto audio_data = data;
    audio_data.parameters["file_category"] = "audio";
    const auto featureless = compiler.Compile(
        {audio_data, dense, loss, optimizer},
        {Link(1, 1, 101, 2, 201), Link(2, 2, 202, 4, 401), Link(3, 1, 102, 4, 402), Link(4, 4, 403, 5, 501)},
        true);
    // With no feature node the model reads the raw waveform (TOFIX251
    // 251.10d); a Dense first cannot, and is refused on the Data Input, where
    // the quick fix adds the feature node.
    bool on_data_input = false;
    for (const auto& issue : featureless.issues)
        on_data_input = on_data_input || (issue.error_code == cyxwiz::errors::Compiler::AudioFeaturesMissing &&
                                          issue.node_id == audio_data.id);
    Check(!featureless.is_valid && on_data_input,
          "a Dense first on the raw waveform must be refused with CW-C-0205 on the Data Input");
    auto mel = Node(12, gui::NodeType::MelSpectrogram, "Mel", {Pin(1201, gui::PinType::Tensor, "Input", true)},
                    {Pin(1202, gui::PinType::Tensor, "Output", false)});
    const auto featured = compiler.Compile(
        {audio_data, mel, dense, loss, optimizer},
        {Link(1, 1, 101, 12, 1201), Link(2, 12, 1202, 2, 201), Link(3, 2, 202, 4, 401), Link(4, 1, 102, 4, 402),
         Link(5, 4, 403, 5, 501)},
        true);
    Check(!HasIssueCode(featured, cyxwiz::errors::Compiler::AudioFeaturesMissing),
          "a Mel Spectrogram on the path makes the features");
    cyxwiz::SetGraphCompilerDatasetHooks(saved_hooks);

    auto configured_optimizer = optimizer;
    configured_optimizer.type = gui::NodeType::AdamW;
    configured_optimizer.name = "Configured AdamW";
    configured_optimizer.parameters = {
        {"learning_rate", "0.004"},
        {"lr", "0.009"},
        {"beta1", "0.8"},
        {"beta2", "0.95"},
        {"epsilon", "2e-7"},
        {"weight_decay", "0.03"},
    };
    auto optimizer_config = compiler.Compile(
        {data, dense, loss, configured_optimizer},
        {Link(1, 1, 101, 2, 201),
         Link(2, 2, 202, 4, 401),
         Link(3, 1, 102, 4, 402),
         Link(4, 4, 403, 5, 501)},
        true);
    Check(optimizer_config.is_valid,
          "valid AdamW hyperparameters should compile");
    Check(std::fabs(optimizer_config.learning_rate - 0.004f) < 1e-7f &&
              std::fabs(optimizer_config.beta1 - 0.8f) < 1e-7f &&
              std::fabs(optimizer_config.beta2 - 0.95f) < 1e-7f &&
              std::fabs(optimizer_config.epsilon - 2e-7f) < 1e-10f &&
              std::fabs(optimizer_config.weight_decay - 0.03f) < 1e-7f,
          "compiler should retain every AdamW backend setting");
    Check(HasIssueText(optimizer_config,
                       "learning_rate is authoritative"),
          "canonical learning_rate should win over a conflicting legacy lr");

    auto overflow_optimizer = configured_optimizer;
    overflow_optimizer.parameters = {{"learning_rate", "1e20"}, {"weight_decay", "1e20"}};
    auto decay_config = compiler.Compile(
        {data, dense, loss, overflow_optimizer},
        {Link(1, 1, 101, 2, 201),
         Link(2, 2, 202, 4, 401),
         Link(3, 1, 102, 4, 402),
         Link(4, 4, 403, 5, 501)},
        true);
    Check(!decay_config.is_valid && HasIssueText(decay_config, "weight_decay") &&
              HasIssueCode(decay_config, cyxwiz::errors::Compiler::InvalidParameter),
          "AdamW must reject overflow before model construction");

    configured_optimizer.parameters["beta1"] = "not-a-number";
    optimizer_config = compiler.Compile(
        {data, dense, loss, configured_optimizer},
        {Link(1, 1, 101, 2, 201),
         Link(2, 2, 202, 4, 401),
         Link(3, 1, 102, 4, 402),
         Link(4, 4, 403, 5, 501)},
        true);
    Check(!optimizer_config.is_valid,
          "malformed optimizer hyperparameters should fail without throwing");
    Check(HasIssueCode(optimizer_config,
                       cyxwiz::errors::Compiler::InvalidParameter),
          "malformed optimizer hyperparameters should expose invalid-parameter code");

    const auto& plan = config.graph_plan;
    Check(plan.available, "valid selected training path should produce graph plan");
    Check(plan.data_node_id == 1, "graph plan should record selected data node");
    Check(plan.heads.size() == 1 && plan.heads.front().loss_node_id == 4,
          "graph plan should record selected loss node");
    Check(plan.optimizer_node_id == 5, "graph plan should record selected optimizer node");
    Check(plan.data_pin_id == 101, "graph plan should record data output pin");
    Check(plan.label_pin_id == 102, "graph plan should record label output pin");
    Check(!plan.heads.empty() && plan.heads.front().prediction_pin_id == 401,
          "graph plan should record loss prediction pin");
    Check(!plan.heads.empty() && plan.heads.front().label_target_pin_id == 402,
          "graph plan should record loss target pin");
    Check(!plan.heads.empty() && plan.heads.front().loss_output_pin_id == 403,
          "graph plan should record loss output pin");

    Check(HasPlanNode(plan, 1), "graph plan should include data node");
    Check(HasPlanNode(plan, 2), "graph plan should include dense node");
    Check(HasPlanNode(plan, 4), "graph plan should include loss node");
    Check(HasPlanNode(plan, 5), "graph plan should include optimizer node");
    Check(!HasPlanNode(plan, 6), "graph plan should exclude disconnected deferred node");
    Check(!HasPlanNode(plan, 7), "graph plan should exclude disconnected side output");
    Check(plan.nodes.size() == 4, "graph plan should contain only selected path nodes");

    Check(HasPlanEdge(plan, 1, 101, 2, 201),
          "graph plan should include data-to-dense edge");
    Check(HasPlanEdge(plan, 2, 202, 4, 401),
          "graph plan should include dense-to-loss prediction edge");
    Check(HasPlanEdge(plan, 1, 102, 4, 402),
          "graph plan should include labels-to-loss target edge");
    Check(HasPlanEdge(plan, 4, 403, 5, 501),
          "graph plan should include loss-to-optimizer edge");
    Check(plan.edges.size() == 4, "graph plan should contain only selected path edges");

    auto stale_generated_dense = dense;
    stale_generated_dense.name = "Dense (128)";
    stale_generated_dense.parameters["units"] = "512";
    nodes = {data, stale_generated_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "compiler should accept a Dense node with a stale generated name");
    Check(config.layers.size() == 1 && config.layers.front().units == 512,
          "Dense execution width should come from the units parameter");
    Check(config.layers.front().name == "Dense (512)",
          "compiled Dense name should report the configured execution width");
    const auto* dense_placement = FindPlacement(config, stale_generated_dense.id);
    Check(dense_placement != nullptr &&
              dense_placement->node_name == "Dense (512)",
          "Dense placement should report the configured execution width");

    auto custom_named_dense = stale_generated_dense;
    custom_named_dense.name = "Classifier Head";
    custom_named_dense.parameters["units"] = "256";
    config = compiler.Compile({data, custom_named_dense, loss, optimizer},
                              links,
                              true);
    Check(config.is_valid && config.layers.front().name == "Classifier Head",
          "compiler should preserve custom Dense names");

    auto invalid_dense = stale_generated_dense;
    invalid_dense.parameters["units"] = "not-a-number";
    config = compiler.Compile({data, invalid_dense, loss, optimizer},
                              links,
                              true);
    Check(!config.is_valid &&
              HasIssueCode(config,
                           cyxwiz::errors::Compiler::InvalidParameter),
          "malformed Dense units should fail closed with an invalid-parameter code");

    auto leaky_relu = Node(
        8,
        gui::NodeType::LeakyReLU,
        "Leaky ReLU",
        {Pin(801, gui::PinType::Tensor, "Input", true)},
        {Pin(802, gui::PinType::Tensor, "Output", false)});
    leaky_relu.parameters["negative_slope"] = "0";
    const std::vector<gui::NodeLink> activation_links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 8, 801),
        Link(3, 8, 802, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };
    config = compiler.Compile(
        {data, dense, leaky_relu, loss, optimizer},
        activation_links,
        true);
    Check(config.is_valid && config.layers.size() == 2 &&
              config.layers[1].negative_slope == 0.0f,
          "compiler should preserve an explicit zero LeakyReLU slope");

    leaky_relu.parameters["negative_slope"] = "nan";
    config = compiler.Compile(
        {data, dense, leaky_relu, loss, optimizer},
        activation_links,
        true);
    Check(!config.is_valid &&
              HasIssueCode(config,
                           cyxwiz::errors::Compiler::InvalidParameter),
          "non-finite LeakyReLU slope should fail closed at compile time");

    auto elu = leaky_relu;
    elu.type = gui::NodeType::ELU;
    elu.name = "ELU";
    elu.parameters.clear();
    elu.parameters["alpha"] = "0";
    config = compiler.Compile({data, dense, elu, loss, optimizer},
                              activation_links,
                              true);
    Check(!config.is_valid &&
              HasIssueCode(config,
                           cyxwiz::errors::Compiler::InvalidParameter),
          "non-positive ELU alpha should fail closed at compile time");

    gui::RefreshGeneratedNodeName(stale_generated_dense);
    Check(stale_generated_dense.name == "Dense (512)",
          "property edits should refresh generated Dense names");

    struct OptimizerCase {
        gui::NodeType node_type;
        cyxwiz::OptimizerType optimizer_type;
        const char* name;
    };

    const std::vector<OptimizerCase> optimizer_cases = {
        {gui::NodeType::SGD, cyxwiz::OptimizerType::SGD, "SGD"},
        {gui::NodeType::Adam, cyxwiz::OptimizerType::Adam, "Adam"},
        {gui::NodeType::AdamW, cyxwiz::OptimizerType::AdamW, "AdamW"},
        {gui::NodeType::RMSprop, cyxwiz::OptimizerType::RMSprop, "RMSprop"},
        {gui::NodeType::Adagrad, cyxwiz::OptimizerType::AdaGrad, "Adagrad"},
        {gui::NodeType::NAdam, cyxwiz::OptimizerType::NAdam, "NAdam"},
        {gui::NodeType::Adadelta, cyxwiz::OptimizerType::Adadelta, "Adadelta"},
        {gui::NodeType::LAMB, cyxwiz::OptimizerType::LAMB, "LAMB"},
        {gui::NodeType::Lion, cyxwiz::OptimizerType::Lion, "Lion"},
        {gui::NodeType::Adamax, cyxwiz::OptimizerType::Adamax, "Adamax"},
        {gui::NodeType::RAdam, cyxwiz::OptimizerType::RAdam, "RAdam"},
        {gui::NodeType::Adafactor, cyxwiz::OptimizerType::Adafactor, "Adafactor"},
        {gui::NodeType::Muon, cyxwiz::OptimizerType::Muon, "Muon"},
        {gui::NodeType::ASGD, cyxwiz::OptimizerType::ASGD, "ASGD"},
        {gui::NodeType::Rprop, cyxwiz::OptimizerType::Rprop, "Rprop"},
        {gui::NodeType::LARS, cyxwiz::OptimizerType::LARS, "LARS"},
    };

    for (const auto& optimizer_case : optimizer_cases) {
        auto selected_optimizer = optimizer;
        selected_optimizer.type = optimizer_case.node_type;
        selected_optimizer.name = optimizer_case.name;
        selected_optimizer.parameters["learning_rate"] = "0.002";

        nodes = {data, dense, loss, selected_optimizer};
        links = {
            Link(1, 1, 101, 2, 201),
            Link(2, 2, 202, 4, 401),
            Link(3, 1, 102, 4, 402),
            Link(4, 4, 403, 5, 501),
        };

        config = compiler.Compile(nodes, links, true);
        Check(config.is_valid,
              std::string("compiler should accept optimizer ") + optimizer_case.name);
        Check(config.optimizer_node_id == 5,
              std::string("compiler should select optimizer ") + optimizer_case.name);
        Check(config.GetOptimizerType() == optimizer_case.optimizer_type,
              std::string("compiler should map backend type for ") + optimizer_case.name);
        Check(config.GetOptimizerName() == optimizer_case.name,
              std::string("compiler should preserve optimizer name for ") + optimizer_case.name);
        Check(config.learning_rate == 0.002f,
              std::string("compiler should extract learning rate for ") + optimizer_case.name);
    }

    for (const auto& unsupported_case :
         cyxwiz::GetPipelineUnsupportedSequentialModelLayerCapabilities()) {
        auto unsupported = Node(17,
                                unsupported_case.node_type,
                                "UnsupportedLayer",
                                {Pin(1701, gui::PinType::Tensor, "Input", true)},
                                {Pin(1702, gui::PinType::Tensor, "Output", false)});
        if (unsupported_case.node_type == gui::NodeType::Conv2D) {
            // Saved graphs use this legacy design value. A blocked node must
            // report capability truth instead of attempting numeric parsing.
            unsupported.parameters["padding"] = "same";
        }

        nodes = {data, unsupported, loss, optimizer};
        links = {
            Link(1, 1, 101, 17, 1701),
            Link(2, 17, 1702, 4, 401),
            Link(3, 1, 102, 4, 402),
            Link(4, 4, 403, 5, 501),
        };

        config = compiler.Compile(nodes, links, true);
        Check(!config.is_valid,
              "unsupported layer should block compile");
        Check(!HasIssueText(config, "Graph must have at least one model layer"),
              "unsupported sequential layer should count as a model layer for validation");
        const auto placement_summary = config.SummarizeBackendPlacements();
        Check(placement_summary.unknown == 0,
              "unsupported layer should not report unknown backend placement");
        Check(placement_summary.unsupported == 1,
              "unsupported layer should report unsupported backend placement");
        Check(!config.backend_placements.empty() &&
                  config.backend_placements.front().status ==
                      cyxwiz::BackendPlacementStatus::Unsupported,
              "unsupported layer placement status should be unsupported");
        Check(!config.backend_placements.empty() &&
                  config.backend_placements.front().reason_code ==
                      cyxwiz::BackendPlacementReason::
                          UnsupportedSequentialModelLayer,
              "unsupported layer placement should use central reason code");
        Check(HasIssueCode(config,
                           cyxwiz::errors::Compiler::UnsupportedTrainingNode),
              "unsupported sequential layer should expose unsupported-node code");
        Check(HasIssueText(config, unsupported_case.reason),
              "unsupported layer should report backend gap");
    }

    auto recurrent = Node(
        38,
        gui::NodeType::LSTM,
        "Recurrent Contract",
        {Pin(3801, gui::PinType::Tensor, "Input", true)},
        {Pin(3802, gui::PinType::Tensor, "Output", false),
         Pin(3803, gui::PinType::Tensor, "Hidden", false)});
    recurrent.outputs[1].is_required = false;
    recurrent.parameters = {
        {"input_size", "0"},
        {"hidden_size", "8"},
        {"num_layers", "1"},
        {"bidirectional", "true"},
        {"return_sequences", "false"},
        {"dropout", "0.0"},
    };
    nodes = {data, recurrent, loss, optimizer};
    links = {
        Link(1, 1, 101, 38, 3801),
        Link(2, 38, 3802, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid &&
              !HasIssueText(config, "reverse-direction backward gradients"),
          "bidirectional LSTM training should compile through the split path");
    Check(!HasIssueCode(config,
                        cyxwiz::errors::Compiler::UnsupportedTrainingNode),
          "bidirectional LSTM must not carry the unsupported-node code");

    // Dropout between stacked layers, PyTorch's rules: trained with two
    // layers; one layer has nothing to drop (a warning); 1 or more refused.
    recurrent.parameters["bidirectional"] = "false";
    recurrent.parameters["dropout"] = "0.1";
    recurrent.parameters["num_layers"] = "2";
    nodes = {data, recurrent, loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid && !HasIssueText(config, "dropout"),
          "LSTM dropout 0.1 over 2 layers compiles without a word");

    recurrent.parameters["num_layers"] = "1";
    nodes = {data, recurrent, loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid && HasIssueText(config, "with 1 layer it does nothing"),
          "LSTM dropout with 1 layer compiles with a warning that it does nothing");

    recurrent.type = gui::NodeType::GRU;
    recurrent.parameters["bidirectional"] = "true";
    recurrent.parameters["dropout"] = "1.0";
    recurrent.parameters["num_layers"] = "2";
    nodes = {data, recurrent, loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid &&
              HasIssueText(config, "dropout must be a number from 0 up to (not including) 1") &&
              !HasIssueText(config, "reverse-direction backward gradients"),
          "bidirectional GRU dropout 1.0 is refused (PyTorch's range is 0 <= p < 1)");
    recurrent.parameters["num_layers"] = "1";

    recurrent.type = gui::NodeType::LSTM;
    recurrent.parameters["bidirectional"] = "false";
    recurrent.parameters["dropout"] = "0.0";
    nodes = {data, recurrent, loss, optimizer};
    links[1] = Link(2, 38, 3803, 4, 401);
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid &&
              HasIssueText(config, "legacy Hidden output pin is not routed"),
          "connected recurrent Hidden compatibility pin should fail closed");

    auto standalone_mha = Node(37,
                               gui::NodeType::MultiHeadAttention,
                               "Standalone MHA",
                               {Pin(3701, gui::PinType::Tensor, "Query", true),
                                Pin(3702, gui::PinType::Tensor, "Key", true)},
                               {Pin(3703, gui::PinType::Tensor, "Output", false)});
    standalone_mha.parameters["embed_dim"] = "4";
    standalone_mha.parameters["num_heads"] = "2";

    nodes = {data, standalone_mha, loss, optimizer};
    links = {
        Link(1, 1, 101, 37, 3701),
        Link(2, 1, 101, 37, 3702),
        Link(3, 37, 3703, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "connected-key MultiHeadAttention should stay blocked until cross-attention contract exists");
    Check(!HasIssueText(config, "Graph must have at least one model layer"),
          "standalone MultiHeadAttention should count as a model layer for validation");
    Check(HasIssueText(config, "Standalone MHA"),
          "standalone MultiHeadAttention blocker should name the graph node");
    Check(HasIssueText(config, "supports only single-input self-attention"),
          "connected-key MultiHeadAttention blocker should report cross-attention gap");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::UnsupportedTrainingNode),
          "standalone MultiHeadAttention should expose unsupported-node code");
    {
        const auto* mha_placement = FindPlacement(config, 37);
        Check(mha_placement != nullptr,
              "standalone MultiHeadAttention should produce backend placement truth");
        Check(mha_placement->node_type == "MultiHeadAttention",
              "standalone MultiHeadAttention placement should name the node type");
        Check(mha_placement->status ==
                  cyxwiz::BackendPlacementStatus::Gpu,
              "MultiHeadAttention runs on ArrayFire only");
        Check(mha_placement->reason_code ==
                  cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
              "standalone MultiHeadAttention placement should use the ArrayFire tensor reason");
    }

    auto masked_mha = Node(371,
                           gui::NodeType::MultiHeadAttention,
                           "Masked MHA",
                           {Pin(3711, gui::PinType::Tensor, "Query", true),
                            Pin(3712, gui::PinType::Tensor, "Mask", true)},
                           {Pin(3713, gui::PinType::Tensor, "Output", false)});
    masked_mha.parameters["embed_dim"] = "4";
    masked_mha.parameters["num_heads"] = "2";

    nodes = {data, masked_mha, loss, optimizer};
    links = {
        Link(1, 1, 101, 371, 3711),
        Link(2, 1, 101, 371, 3712),
        Link(3, 371, 3713, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "connected-mask MultiHeadAttention should fail closed until mask "
          "execution exists");
    Check(HasIssueText(config, "Key/Value/Context/Mask"),
          "connected-mask MultiHeadAttention should report the unsupported "
          "input contract");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::UnsupportedTrainingNode),
          "connected-mask MultiHeadAttention should expose unsupported-node code");

    auto self_mha = Node(38,
                         gui::NodeType::MultiHeadAttention,
                         "Self MHA",
                         {Pin(3801, gui::PinType::Tensor, "Query", true)},
                         {Pin(3803, gui::PinType::Tensor, "Output", false)});
    self_mha.parameters["embed_dim"] = "4";
    self_mha.parameters["num_heads"] = "2";

    auto self_mha_data = data;
    self_mha_data.parameters["input_shape"] = "[2,4]";
    nodes = {self_mha_data, self_mha, loss, optimizer};
    links = {
        Link(1, 1, 101, 38, 3801),
        Link(2, 38, 3803, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "single-input MultiHeadAttention self-attention should compile");
    Check(config.layers.size() == 1,
          "single-input MultiHeadAttention should produce one compiled layer");
    Check(config.layers.front().type == gui::NodeType::MultiHeadAttention,
          "single-input MultiHeadAttention compiled layer should preserve node type");

    auto cpu_loader = Node(39,
                           gui::NodeType::DataLoader,
                           "Pinned DataLoader",
                           {Pin(3901, gui::PinType::Dataset, "Dataset", true)},
                           {Pin(3902, gui::PinType::Tensor, "Batch", false)});
    cpu_loader.parameters["batch_size"] = "8";
    cpu_loader.parameters["pin_memory"] = "true";

    nodes = {self_mha_data, cpu_loader, self_mha, loss, optimizer};
    links = {
        Link(1, 1, 101, 39, 3901),
        Link(2, 39, 3902, 38, 3801),
        Link(3, 38, 3803, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    // Attention runs on ArrayFire only (TOFIX140), so this is a GPU graph:
    // pin_memory is requested but the batchers have no pinned transfer yet.
    config = compiler.Compile(nodes, links, true);
    {
        // What a remote job trains with is read without compiling, and it is
        // what Compile takes.
        auto loop = compiler.ReadLoopSettings(nodes, links);
        Check(loop.from_data_loader, "the loop settings come from the Data Loader node Compile reads");
        Check(loop.batch_size == config.batch_size && loop.batch_size == 8,
              "the loop settings carry the Data Loader's batch size");
        Check(loop.epochs == config.epochs, "an unset epochs keeps Compile's default");

        auto with_epochs = nodes;
        with_epochs[1].parameters["epochs"] = "50";
        loop = compiler.ReadLoopSettings(with_epochs, links);
        Check(loop.epochs == 50 && loop.epochs == compiler.Compile(with_epochs, links, true).epochs,
              "the loop settings carry the Data Loader's epochs");

        with_epochs[1].parameters["epochs"] = "many";
        Check(compiler.ReadLoopSettings(with_epochs, links).epochs == cyxwiz::TrainingConfiguration{}.epochs,
              "an epochs value that is not a number keeps the default");

        const auto no_loader = compiler.ReadLoopSettings({self_mha_data, self_mha, loss, optimizer}, {
            Link(1, 1, 101, 38, 3801), Link(2, 38, 3803, 4, 401), Link(3, 1, 102, 4, 402), Link(4, 4, 403, 5, 501)});
        Check(!no_loader.from_data_loader && no_loader.batch_size == cyxwiz::TrainingConfiguration{}.batch_size,
              "a graph without a Data Loader reports the defaults");
    }
    Check(config.is_valid,
          "pin_memory attention graph should compile with a warning");
    Check(HasIssueText(config, "pin_memory=true is unsupported by current batchers"),
          "pin_memory on an ArrayFire graph should say the batchers ignore it");
    Check(config.pin_memory_transfer.requested,
          "pin_memory request should be preserved");
    Check(config.pin_memory_transfer.backend == "gpu",
          "pin_memory status should identify the GPU placement");
    Check(config.pin_memory_transfer.effective_mode ==
              cyxwiz::PinMemoryTransferMode::PinnedRequestedButUnsupported,
          "pin_memory status should expose the unsupported mode");
    Check(config.pin_memory_transfer.reason_code ==
              cyxwiz::PinMemoryTransferReason::BackendUnavailable,
          "pin_memory status should expose the backend-unavailable reason");
    Check(config.pin_memory_transfer.NeedsUserWarning(),
          "pin_memory status should require a user warning");

    auto sequence_data = data;
    sequence_data.name = "NER Sentence CSV";
    sequence_data.parameters["file_category"] = "sequence_text";
    sequence_data.parameters["token_column"] = "tokens";
    sequence_data.parameters["tag_column"] = "ner_tags";

    nodes = {sequence_data, dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected sequence DataInput contract should compile");
    Check(!HasIssueText(config, "single tensor/label batch contract"),
          "sequence DataInput contract should not report the old batch limitation");
    Check(config.sequence_batch.enabled,
          "sequence DataInput should populate the sequence batch contract");
    Check(config.sequence_batch.token_column == "tokens",
          "sequence batch contract should capture token column");
    Check(config.sequence_batch.tag_column == "ner_tags",
          "sequence batch contract should capture tag column");
    Check(config.sequence_batch.ignore_index == -100,
          "sequence batch contract should default ignore_index to -100");

    auto sequence_loader = Node(19,
                                gui::NodeType::DataLoader,
                                "Sequence DataLoader",
                                {Pin(1901, gui::PinType::Tensor, "Input", true)},
                                {Pin(1902, gui::PinType::Tensor, "Batch", false)});
    sequence_loader.parameters["batch_size"] = "32";
    sequence_loader.parameters["epochs"] = "11";
    sequence_loader.parameters["num_workers"] = "0";
    sequence_loader.parameters["prefetch_factor"] = "3";
    sequence_loader.parameters["log_interval"] = "4";
    sequence_loader.parameters["validation_freq"] = "2";
    sequence_loader.parameters["seed"] = "1234";
    sequence_loader.parameters["grad_accum_steps"] = "5";
    sequence_loader.parameters["save_best_checkpoint"] = "false";
    sequence_loader.parameters["early_stopping_patience"] = "7";
    sequence_loader.parameters["checkpoint_dir"] = "runs/compiler_contract";
    sequence_loader.parameters["batch_layout"] = "batch_first";
    sequence_loader.parameters["pin_memory"] = "true";

    nodes = {data, sequence_loader, dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 19, 1901),
        Link(2, 19, 1902, 2, 201),
        Link(3, 2, 202, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected sequence DataLoader contract should compile");
    Check(!HasIssueText(config, "single tensor/label batch contract"),
          "sequence DataLoader contract should not report the old batch limitation");
    Check(config.sequence_batch.enabled,
          "sequence DataLoader should populate the sequence batch contract");
    Check(config.sequence_batch.batch_first,
          "sequence DataLoader batch_first layout should be captured");
    Check(config.sequence_batch.ignore_index == -100,
          "sequence DataLoader contract should default ignore_index to -100");
    Check(config.batch_size == 32,
          "DataLoader should own compiled batch size");
    Check(config.epochs == 11,
          "DataLoader should own compiled epoch count");
    Check(config.num_workers == 0,
          "DataLoader should preserve explicit num_workers");
    Check(config.prefetch_factor == 3,
          "DataLoader should preserve prefetch_factor");
    Check(config.log_interval == 4,
          "DataLoader should preserve log_interval");
    Check(config.validation_freq == 2,
          "DataLoader should preserve validation_freq");
    Check(config.dataloader_seed == 1234,
          "DataLoader should preserve seed");
    Check(config.grad_accum_steps == 5,
          "DataLoader should preserve grad_accum_steps");
    Check(!config.save_best_checkpoint,
          "DataLoader should preserve save_best_checkpoint policy");
    Check(config.early_stopping_patience == 7,
          "DataLoader should preserve early stopping patience");
    Check(config.checkpoint_dir == "runs/compiler_contract",
          "DataLoader should preserve checkpoint directory");
    Check(HasIssueText(config, "pin_memory=true is unsupported"),
          "DataLoader should surface unsupported pin_memory as a compiler warning");
    Check(config.pin_memory_transfer.requested,
          "DataLoader should preserve pin_memory as a runtime capability request");
    Check(config.pin_memory_transfer.node_id == 19,
          "pin_memory transfer status should identify the DataLoader node");
    Check(config.pin_memory_transfer.batch_size == 32,
          "pin_memory transfer status should include compiled batch size");
    Check(config.pin_memory_transfer.effective_mode ==
              cyxwiz::PinMemoryTransferMode::PinnedRequestedButUnsupported,
          "pin_memory transfer status should expose unsupported effective mode");
    Check(config.pin_memory_transfer.reason_code ==
              cyxwiz::PinMemoryTransferReason::BackendUnavailable,
          "pin_memory transfer status should expose unsupported reason code");
    Check(config.pin_memory_transfer.NeedsUserWarning(),
          "unsupported pin_memory transfer status should require user warning");

    nodes[1].parameters["grad_accum_steps"] = "100001";
    config = compiler.Compile(nodes, links, true);
    Check(config.grad_accum_steps == 100000,
          "DataLoader compiler boundary must enforce the Properties-panel gradient accumulation maximum");

    nodes[1].parameters["grad_accum_steps"] = "0";
    config = compiler.Compile(nodes, links, true);
    Check(config.grad_accum_steps == 1,
          "DataLoader compiler boundary must enforce the Properties-panel gradient accumulation minimum");

    auto sequence_builder = Node(22,
                                 gui::NodeType::NERSequenceBuilder,
                                 "NER Sequence Builder",
                                 {Pin(2201, gui::PinType::Dataset, "Rows", true)},
                                 {Pin(2202, gui::PinType::Tensor, "Sequence Samples", false)});
    sequence_builder.parameters["token_column"] = "tokens";
    sequence_builder.parameters["pos_column"] = "pos_tags";
    sequence_builder.parameters["tag_column"] = "ner_tags";
    sequence_builder.parameters["sentence_id_column"] = "sentence_id";
    sequence_builder.parameters["max_sequence_length"] = "8";
    sequence_builder.parameters["ignore_index"] = "-100";

    nodes = {data, sequence_builder, dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 22, 2201),
        Link(2, 22, 2202, 2, 201),
        Link(3, 2, 202, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected first-class NERSequenceBuilder should compile");
    Check(!HasIssueText(config, "single tensor/label batch contract"),
          "first-class NERSequenceBuilder should not report the old batch limitation");
    Check(config.sequence_batch.enabled,
          "first-class NERSequenceBuilder should populate sequence batch contract");
    Check(config.sequence_batch.token_column == "tokens",
          "first-class NERSequenceBuilder should capture token column");
    Check(config.sequence_batch.pos_column == "pos_tags",
          "first-class NERSequenceBuilder should capture POS column");
    Check(config.sequence_batch.tag_column == "ner_tags",
          "first-class NERSequenceBuilder should capture tag column");
    Check(config.sequence_batch.sentence_id_column == "sentence_id",
          "first-class NERSequenceBuilder should capture sentence id column");
    Check(config.sequence_batch.max_sequence_length == 8,
          "first-class NERSequenceBuilder should capture max sequence length");
    Check(config.sequence_batch.ignore_index == -100,
          "first-class NERSequenceBuilder should capture ignore_index");

    auto encoded_ner = Node(20,
                            gui::NodeType::Dense,
                            "Sentence Sequences",
                            {Pin(2001, gui::PinType::Tensor, "Input", true)},
                            {Pin(2002, gui::PinType::Tensor, "Output", false)});
    encoded_ner.parameters["units"] = "128";
    encoded_ner.parameters["bio_scheme"] = "BIO";
    encoded_ner.parameters["token_column"] = "tokens";
    encoded_ner.parameters["tag_column"] = "ner_tags";

    nodes = {data, encoded_ner, loss, optimizer};
    links = {
        Link(1, 1, 101, 20, 2001),
        Link(2, 20, 2002, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "Dense-encoded NER target-design node should block compile");
    Check(HasIssueText(config, "encoded as Dense"),
          "Dense-encoded NER node should report Dense encoding mismatch");
    Check(HasIssueText(config, "first-class sequence/NER nodes"),
          "Dense-encoded NER node should report missing NER contract");

    auto encoded_side_output = Node(21,
                                    gui::NodeType::Output,
                                    "Encoded Side Output",
                                    {Pin(2101, gui::PinType::Tensor, "Input", true)},
                                    {});

    nodes = {data, dense, loss, optimizer, encoded_ner, encoded_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 1, 101, 20, 2001),
        Link(6, 20, 2002, 21, 2101),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side Dense-encoded target-design node should not block selected path");
    Check(!HasIssueText(config, "Sentence Sequences"),
          "side Dense-encoded target-design node should not be reported");

    auto decoder = Node(26,
                        gui::NodeType::TransformerDecoder,
                        "Decoder LM",
                        {Pin(2601, gui::PinType::Tensor, "Input", true),
                         Pin(2602, gui::PinType::Tensor, "Memory", true)},
                        {Pin(2603, gui::PinType::Tensor, "Output", false)});
    decoder.parameters["d_model"] = "2";
    decoder.parameters["nhead"] = "1";
    decoder.parameters["num_layers"] = "1";

    nodes = {data, dense, decoder, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 26, 2601),
        Link(3, 2, 202, 26, 2602),
        Link(4, 26, 2603, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected TransformerDecoder path with Memory input should not compile without seq2seq contract");
    Check(HasIssueText(config, "connected Memory input"),
          "TransformerDecoder Memory path should report missing seq2seq/cross-attention contract");
    Check(HasIssueText(config, "decoder-only causal self-attention"),
          "TransformerDecoder Memory path should name the supported decoder-only contract");

    auto decoder_only = decoder;
    decoder_only.name = "Decoder Only LM";
    decoder_only.inputs[1].is_required = false;

    nodes = {data, dense, decoder_only, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 26, 2601),
        Link(3, 26, 2603, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "decoder-only TransformerDecoder path should compile under current engine support");
    Check(config.SummarizeBackendPlacements().cpu == 0,
          "decoder-only TransformerDecoder path runs on ArrayFire only: no CPU placement");
    Check(config.SummarizeBackendPlacements().unknown == 0,
          "decoder-only TransformerDecoder path should not carry unknown backend placement");

    auto decoder_side_output = Node(27,
                                    gui::NodeType::Output,
                                    "Decoder Side Output",
                                    {Pin(2701, gui::PinType::Tensor, "Input", true)},
                                    {});

    nodes = {data, dense, loss, optimizer, decoder, decoder_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 2, 202, 26, 2601),
        Link(6, 2, 202, 26, 2602),
        Link(7, 26, 2603, 27, 2701),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side TransformerDecoder outside selected training path should not block compile");
    Check(!HasIssueText(config, "Decoder LM"),
          "side TransformerDecoder should not be reported");

    auto causal_dense = dense;
    causal_dense.name = "Causal Dense Sketch";
    causal_dense.parameters["causal"] = "true";

    nodes = {data, causal_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected causal/generative objective sketch should be invalid");
    Check(HasIssueText(config, "causal"),
          "causal sketch should report the matched generative parameter");
    Check(HasIssueText(config, "causal language-model contract"),
          "causal sketch should report missing causal language-model contract");

    // Multi-Head Attention implements causal itself: its own setting is not
    // a generative sketch (it was refused before the fix).
    auto causal_attention = causal_dense;
    causal_attention.type = gui::NodeType::MultiHeadAttention;
    causal_attention.name = "Causal Attention";
    causal_attention.parameters = {{"embed_dim", "4"}, {"num_heads", "2"}, {"causal", "true"}};
    nodes = {data, causal_attention, loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(!HasIssueText(config, "causal language-model contract"),
          "Multi-Head Attention's own causal setting is not refused as a generative sketch");

    auto pretrained = Node(28,
                           gui::NodeType::PretrainedMobileNet,
                           "Imported MobileNet",
                           {Pin(2801, gui::PinType::Tensor, "Image", true)},
                           {Pin(2802, gui::PinType::Tensor, "Features", false)});

    nodes = {data, pretrained, loss, optimizer};
    links = {
        Link(1, 1, 101, 28, 2801),
        Link(2, 28, 2802, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected pretrained model training path should be invalid");
    Check(HasIssueText(config, "imported/pretrained fine-tuning"),
          "pretrained path should report missing import-to-training contract");
    Check(HasIssueText(config, "parameter mapping"),
          "pretrained path should report missing parameter mapping contract");

    auto pretrained_side_output = Node(29,
                                       gui::NodeType::Output,
                                       "Imported Side Output",
                                       {Pin(2901, gui::PinType::Tensor, "Input", true)},
                                       {});

    nodes = {data, dense, loss, optimizer, pretrained, pretrained_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 1, 101, 28, 2801),
        Link(6, 28, 2802, 29, 2901),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side pretrained model outside selected training path should not block compile");
    Check(!HasIssueText(config, "Imported MobileNet"),
          "side pretrained model should not be reported");

    auto fine_tune_dense = dense;
    fine_tune_dense.name = "Fine Tune Dense Sketch";
    fine_tune_dense.parameters["fine_tune"] = "true";
    fine_tune_dense.parameters["pretrained_model_path"] = "bert-base-uncased";

    nodes = {data, fine_tune_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected imported/fine-tune sketch should be invalid");
    Check(HasIssueText(config, "fine_tune"),
          "fine-tune sketch should report the matched parameter");
    Check(HasIssueText(config, "freeze/unfreeze ownership"),
          "fine-tune sketch should report missing freeze contract");

    auto detector = Node(32,
                         gui::NodeType::DNNDetect,
                         "Detector Sketch",
                         {Pin(3201, gui::PinType::Tensor, "Image", true)},
                         {Pin(3202, gui::PinType::Tensor, "Detections", false)});
    detector.parameters["confidence"] = "0.5";

    nodes = {data, detector, loss, optimizer};
    links = {
        Link(1, 1, 101, 32, 3201),
        Link(2, 32, 3202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected detection training path should be invalid");
    Check(HasIssueText(config, "detection/segmentation training"),
          "detection path should report missing detection training contract");
    Check(HasIssueText(config, "box/mask/class target materialization"),
          "detection path should report missing target materialization");

    auto detector_side_output = Node(33,
                                     gui::NodeType::Output,
                                     "Detector Side Output",
                                     {Pin(3301, gui::PinType::Tensor, "Input", true)},
                                     {});

    nodes = {data, dense, loss, optimizer, detector, detector_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 1, 101, 32, 3201),
        Link(6, 32, 3202, 33, 3301),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side detection node outside selected training path should not block compile");
    Check(!HasIssueText(config, "Detector Sketch"),
          "side detection node should not be reported");

    auto detection_dense = dense;
    detection_dense.name = "Detection Dense Sketch";
    detection_dense.parameters["bbox_column"] = "boxes";
    detection_dense.parameters["mask_column"] = "masks";

    nodes = {data, detection_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected detection target sketch should be invalid");
    Check(HasIssueText(config, "bbox_column"),
          "detection sketch should report the matched parameter");
    Check(HasIssueText(config, "multi-head loss contract"),
          "detection sketch should report missing multi-head loss contract");

    auto time_distributed = Node(34,
                                 gui::NodeType::TimeDistributed,
                                 "Token Head Sketch",
                                 {Pin(3401, gui::PinType::Tensor, "Input", true)},
                                 {Pin(3402, gui::PinType::Tensor, "Output", false)});

    nodes = {data, dense, time_distributed, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 34, 3401),
        Link(3, 34, 3402, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected TimeDistributed path over non-sequence tensor should be invalid");
    Check(HasIssueText(config, "TimeDistributed"),
          "TimeDistributed path should report the wrapper");
    Check(HasIssueText(config, "sequence input shape"),
          "TimeDistributed path should report the required sequence shape");

    auto time_distributed_side_output = Node(35,
                                             gui::NodeType::Output,
                                             "Token Head Side Output",
                                             {Pin(3501, gui::PinType::Tensor, "Input", true)},
                                             {});

    nodes = {data, dense, loss, optimizer, time_distributed,
             time_distributed_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 2, 202, 34, 3401),
        Link(6, 34, 3402, 35, 3501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side TimeDistributed outside selected training path should not block compile");
    Check(!HasIssueText(config, "Token Head Sketch"),
          "side TimeDistributed should not be reported");

    auto per_token_dense = dense;
    per_token_dense.name = "Per Token Dense Sketch";
    per_token_dense.parameters["per_token_head"] = "true";

    nodes = {data, per_token_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected per-token head sketch should be invalid");
    Check(HasIssueText(config, "per_token_head"),
          "per-token sketch should report the matched parameter");
    Check(HasIssueText(config, "per-token metrics"),
          "per-token sketch should report missing metrics contract");

    auto vae_sketch = dense;
    vae_sketch.id = 36;
    vae_sketch.name = "VAE";
    vae_sketch.inputs = {Pin(3601, gui::PinType::Tensor, "Input", true)};
    vae_sketch.outputs = {Pin(3602, gui::PinType::Tensor, "Output", false)};

    nodes = {data, vae_sketch, loss, optimizer};
    links = {
        Link(1, 1, 101, 36, 3601),
        Link(2, 36, 3602, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected VAE-style training sketch should be invalid");
    Check(HasIssueText(config, "VAE"),
          "VAE sketch should report the matched sketch name");
    Check(HasIssueText(config, "latent KL-loss contracts"),
          "VAE sketch should report missing latent KL contract");

    auto vae_side_output = Node(37,
                                gui::NodeType::Output,
                                "VAE Side Output",
                                {Pin(3701, gui::PinType::Tensor, "Input", true)},
                                {});

    nodes = {data, dense, loss, optimizer, vae_sketch, vae_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 1, 101, 36, 3601),
        Link(6, 36, 3602, 37, 3701),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side VAE sketch outside selected training path should not block compile");
    Check(!HasIssueText(config, "latent KL-loss contracts"),
          "side VAE sketch should not be reported");

    auto gan_dense = dense;
    gan_dense.name = "GAN Dense Sketch";
    gan_dense.parameters["generator_loss"] = "non_saturating";
    gan_dense.parameters["diffusion_timestep"] = "t";

    nodes = {data, gan_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected GAN/diffusion marker sketch should be invalid");
    Check(HasIssueText(config, "generator_loss"),
          "GAN/diffusion sketch should report the matched parameter");
    Check(HasIssueText(config, "alternating optimizer"),
          "GAN/diffusion sketch should report missing training-step contract");

    auto metric_sketch = dense;
    metric_sketch.id = 38;
    metric_sketch.name = "PairDatasetBuilder";
    metric_sketch.inputs = {Pin(3801, gui::PinType::Tensor, "Input", true)};
    metric_sketch.outputs = {Pin(3802, gui::PinType::Tensor, "Output", false)};

    nodes = {data, metric_sketch, loss, optimizer};
    links = {
        Link(1, 1, 101, 38, 3801),
        Link(2, 38, 3802, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected metric-learning sketch should be invalid");
    Check(HasIssueText(config, "sketches metric-learning training") &&
              HasIssueText(config, "PairDatasetBuilder"),
          "legacy Dense-name metric-learning sketch should report the matched "
          "compatibility marker and missing workflow owner");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::UnsupportedTrainingNode),
          "metric-learning sketch should expose the unsupported-node code");
    Check(config.metric_learning_graph.detected,
          "metric-learning contract should detect selected PairDatasetBuilder sketch");
    Check(!config.metric_learning_graph.executable,
          "metric-learning graph contract should remain non-executable");
    Check(config.metric_learning_graph.kind ==
              cyxwiz::MetricLearningGraphKind::PairTraining,
          "PairDatasetBuilder sketch should infer the pair-training kind");
    Check(config.metric_learning_graph.pair_dataset_builder_node_ids.size() == 1 &&
              config.metric_learning_graph.pair_dataset_builder_node_ids[0] == 38,
          "metric-learning contract should record the pair batch source sketch");
    Check(HasMetricLearningBlocker(config, "visual metric-learning graph execution"),
          "metric-learning contract should record the graph execution blocker");

    auto typed_pair_score_output = Node(
        42,
        gui::NodeType::PairScoreOutput,
        "Renamed Pair Scorer",
        {Pin(4201, gui::PinType::Tensor, "Embedding A", true),
         Pin(4202, gui::PinType::Tensor, "Embedding B", true)},
        {Pin(4203, gui::PinType::Dataset, "Pair Scores", false)});

    nodes = {data, dense, typed_pair_score_output, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 42, 4201),
        Link(3, 2, 202, 42, 4202),
        Link(4, 42, 4203, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "a Pair Score Output between the model and its loss should be invalid");
    Check(!config.metric_learning_graph.detected,
          "a Pair Score Output alone does not make a model a metric-learning one");
    Check(config.metric_learning_graph.pair_score_output_node_ids.size() == 1 &&
              config.metric_learning_graph.pair_score_output_node_ids[0] == 42,
          "metric-learning contract should record pair-score output node");
    // It reads a layer beside the model: with the loss after it, the loss has
    // no numbers of the model to train on.
    Check(HasIssueText(config, cyxwiz::IssueLevel::Error,
                       "Pair Score Output 'Renamed Pair Scorer' gives the loss nothing to train on: link the loss from "
                       "the layer before it, and keep this node beside it"),
          "Pair Score Output before the loss should say what the loss needs");

    auto metric_side_output = Node(39,
                                   gui::NodeType::Output,
                                   "Metric Side Output",
                                   {Pin(3901, gui::PinType::Tensor, "Input", true)},
                                   {});

    nodes = {data, dense, loss, optimizer, metric_sketch,
             metric_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 1, 101, 38, 3801),
        Link(6, 38, 3802, 39, 3901),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side metric-learning sketch outside selected path should not block compile");
    Check(!HasIssueText(config, "sketches metric-learning training"),
          "side metric-learning sketch should not be reported");

    auto triplet_dense = dense;
    triplet_dense.name = "Triplet Dense Sketch";
    triplet_dense.parameters["anchor_column"] = "anchor_text";
    triplet_dense.parameters["positive_column"] = "positive_text";
    triplet_dense.parameters["negative_column"] = "negative_text";

    nodes = {data, triplet_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected triplet marker sketch should be invalid");
    Check(HasIssueText(config, "anchor_column"),
          "triplet sketch should report the matched parameter");
    Check(HasIssueText(config, "no typed visual graph or TrainingExecutor owner"),
          "legacy triplet-column sketch should report the missing workflow owner");
    Check(config.metric_learning_graph.detected,
          "metric-learning contract should detect triplet column sketch");
    Check(config.metric_learning_graph.kind ==
              cyxwiz::MetricLearningGraphKind::TripletTraining,
          "triplet columns should infer triplet-training contract kind");
    Check(config.metric_learning_graph.triplet_dataset_builder_node_ids.size() == 1 &&
              config.metric_learning_graph.triplet_dataset_builder_node_ids[0] == 2,
          "metric-learning contract should record triplet batch source sketch");

    auto gnn_sketch = dense;
    gnn_sketch.id = 40;
    gnn_sketch.name = "GATConv";
    gnn_sketch.inputs = {Pin(4001, gui::PinType::Tensor, "Input", true)};
    gnn_sketch.outputs = {Pin(4002, gui::PinType::Tensor, "Output", false)};

    nodes = {data, gnn_sketch, loss, optimizer};
    links = {
        Link(1, 1, 101, 40, 4001),
        Link(2, 40, 4002, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected GNN sketch should be invalid");
    Check(HasIssueText(config, "GATConv"),
          "GNN sketch should report the matched sketch name");
    Check(HasIssueText(config, "edge-index/adjacency routing"),
          "GNN sketch should report missing edge-index contract");

    auto gnn_side_output = Node(41,
                                gui::NodeType::Output,
                                "GNN Side Output",
                                {Pin(4101, gui::PinType::Tensor, "Input", true)},
                                {});

    nodes = {data, dense, loss, optimizer, gnn_sketch, gnn_side_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 1, 101, 40, 4001),
        Link(6, 40, 4002, 41, 4101),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side GNN sketch outside selected path should not block compile");
    Check(!HasIssueText(config, "edge-index/adjacency routing"),
          "side GNN sketch should not be reported");

    auto edge_index_dense = dense;
    edge_index_dense.name = "Edge Index Dense Sketch";
    edge_index_dense.parameters["edge_index_column"] = "edge_index";
    edge_index_dense.parameters["node_features_column"] = "node_features";

    nodes = {data, edge_index_dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "selected GNN marker sketch should be invalid");
    Check(HasIssueText(config, "edge_index_column"),
          "GNN marker sketch should report the matched parameter");
    Check(HasIssueText(config, "message-passing kernels"),
          "GNN marker sketch should report missing message-passing contract");


    auto blocked_lambda = Node(
        18,
        gui::NodeType::Lambda,
        "Blocked Utility",
        {Pin(1801, gui::PinType::Tensor, "Input", true)},
        {Pin(1802, gui::PinType::Tensor, "Output", false)});
    nodes = {data, blocked_lambda, dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 18, 1801),
        Link(2, 18, 1802, 2, 201),
        Link(3, 2, 202, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };
    config = compiler.Compile(nodes, links, true);
    const auto* lambda_metadata =
        cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(
            gui::NodeType::Lambda);
    Check(!config.is_valid && lambda_metadata != nullptr,
          "unowned Lambda should block the selected training path");
    Check(HasIssueText(config, lambda_metadata->brief_description),
          "Lambda compile error should use metadata contract truth");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::UnsupportedTrainingNode),
          "unowned Lambda should expose the unsupported-node code");

    const auto parameter_runtime =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::Parameter);
    Check(parameter_runtime.mode == cyxwiz::PipelineRuntimeSupportMode::FailClosed &&
              parameter_runtime.fail_closed_reason != nullptr &&
              std::string(parameter_runtime.fail_closed_reason).find(
                  "model-registration") != std::string::npos,
          "source-like Parameter should retain its canonical fail-closed runtime contract");

    auto abs = Node(8,
                    gui::NodeType::TensorAbs,
                    "Abs",
                    {Pin(801, gui::PinType::Tensor, "Input", true)},
                    {Pin(802, gui::PinType::Tensor, "Output", false)});

    auto add = Node(9,
                    gui::NodeType::Add,
                    "Runtime Add",
                    {Pin(901, gui::PinType::Tensor, "Input 1", true),
                     Pin(902, gui::PinType::Tensor, "Input 2", true)},
                    {Pin(903, gui::PinType::Tensor, "Output", false)});

    nodes = {data, abs, add, loss, optimizer};
    links = {
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 9, 901),
        Link(3, 1, 101, 9, 902),
        Link(4, 9, 903, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected training path with backend-supported Add should compile");
    Check(!HasIssueText(config, "Runtime Add"),
          "supported graph-runtime Add should not be reported as deferred");
    Check(config.layers.size() == 1,
          "selected Add graph should still extract the unary tensor layer");
    const auto* abs_placement = FindPlacement(config, 8);
    Check(abs_placement != nullptr,
          "selected Add graph should report unary layer backend placement");
    Check(abs_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "selected unary tensor layer should remain ArrayFire-capable");
    // Tensor primitives run on ArrayFire for every dtype and rank (TOFIX140 F4).
    Check(abs_placement->fallback_backend == "none" &&
              abs_placement->explanation.find("no native CPU fallback") != std::string::npos,
          "unary tensor layer placement has no CPU fallback");
    Check(abs_placement->explanation.find("CPU fallback") != std::string::npos,
          "unary tensor layer placement should explain CPU fallback");
    Check(config.graph_op_node_ids.size() == 1,
          "selected Add graph should record one graph runtime op");
    Check(HasGraphOpId(config, 9),
          "selected Add graph should record the Add node id");
    Check(config.graph_plan.available,
          "selected Add graph should still produce a graph plan");
    Check(HasPlanNode(config.graph_plan, 9),
          "graph plan should include selected Add node");
    Check(HasPlanEdge(config.graph_plan, 8, 802, 9, 901),
          "graph plan should include Abs-to-Add edge");
    Check(HasPlanEdge(config.graph_plan, 1, 101, 9, 902),
          "graph plan should include Data-to-Add second input edge");
    Check(HasPlanEdge(config.graph_plan, 9, 903, 4, 401),
          "graph plan should include Add-to-loss prediction edge");
    const auto* add_placement = FindPlacement(config, 9);
    Check(add_placement != nullptr,
          "selected Add graph should report graph-op backend placement");
    // Graph ops run on core Tensor operations, ArrayFire only (TOFIX140 F4).
    Check(add_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "selected Add graph op should be reported on the ArrayFire backend");
    Check(add_placement->reason_code ==
              cyxwiz::BackendPlacementReason::GraphRuntimeArrayFire,
          "selected Add graph op should use the graph-runtime ArrayFire reason");
    Check(add_placement->fallback_backend == "none",
          "selected Add graph op has no CPU fallback");
    Check(add_placement->explanation.find("no native CPU fallback") != std::string::npos,
          "selected Add graph op should say a device failure stops the run");
    Check(add_placement->suggested_action.find("No correctness action needed") != std::string::npos,
          "selected Add graph op should avoid noisy fallback warnings");

    auto concat = Node(10,
                       gui::NodeType::Concatenate,
                       "Runtime Concat",
                       {Pin(1001, gui::PinType::Tensor, "Input 1", true),
                        Pin(1002, gui::PinType::Tensor, "Input 2", true)},
                       {Pin(1003, gui::PinType::Tensor, "Output", false)});

    // Since 7f862079 (TOFIX140 A2) a branched graph gives Concatenate its real
    // merged shape (inputs added along dim), so the source needs a known
    // per-sample shape.
    auto concat_data = data;
    concat_data.parameters["shape"] = "[4]";
    nodes = {concat_data, abs, concat, loss, optimizer};
    links = {
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 10, 1001),
        Link(3, 1, 101, 10, 1002),
        Link(4, 10, 1003, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected training path with backend-supported Concatenate should compile");
    Check(!HasIssueCode(config, cyxwiz::errors::Compiler::TensorShapeMismatch),
          "Concatenate of two [4] inputs along dim 1 should not report a shape mismatch");
    Check(!HasIssueText(config, "Runtime Concat"),
          "supported graph-runtime Concatenate should not be reported as deferred");
    Check(config.graph_op_node_ids.size() == 1,
          "selected Concatenate graph should record one graph runtime op");
    Check(HasGraphOpId(config, 10),
          "selected Concatenate graph should record the Concatenate node id");
    Check(HasPlanNode(config.graph_plan, 10),
          "graph plan should include selected Concatenate node");
    Check(HasPlanEdge(config.graph_plan, 8, 802, 10, 1001),
          "graph plan should include Abs-to-Concatenate edge");
    Check(HasPlanEdge(config.graph_plan, 1, 101, 10, 1002),
          "graph plan should include Data-to-Concatenate second input edge");
    Check(HasPlanEdge(config.graph_plan, 10, 1003, 4, 401),
          "graph plan should include Concatenate-to-loss prediction edge");
    const auto* concat_placement = FindPlacement(config, 10);
    Check(concat_placement != nullptr,
          "selected Concatenate graph should report graph-op backend placement");
    Check(concat_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "selected Concatenate graph op should be reported on the ArrayFire backend");
    Check(concat_placement->reason_code ==
              cyxwiz::BackendPlacementReason::GraphRuntimeArrayFire,
          "selected Concatenate graph op should use the graph-runtime ArrayFire reason");

    auto runtime_dot = Node(13,
                            gui::NodeType::TensorDot,
                            "Runtime Dot",
                            {Pin(1301, gui::PinType::Tensor, "A", true),
                             Pin(1302, gui::PinType::Tensor, "B", true)},
                            {Pin(1303, gui::PinType::Tensor, "Output", false)});

    nodes = {data, abs, runtime_dot, loss, optimizer};
    links = {
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 13, 1301),
        Link(3, 1, 101, 13, 1302),
        Link(4, 13, 1303, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected training path with backend-supported TensorDot should compile");
    Check(!HasIssueText(config, "Runtime Dot"),
          "supported graph-runtime TensorDot should not be reported as deferred");
    Check(config.graph_op_node_ids.size() == 1,
          "selected TensorDot graph should record one graph runtime op");
    Check(HasGraphOpId(config, 13),
          "selected TensorDot graph should record the TensorDot node id");
    Check(config.layers.size() == 1,
          "selected TensorDot graph should still extract only the unary tensor layer");
    Check(HasPlanNode(config.graph_plan, 13),
          "graph plan should include selected TensorDot node");
    const auto* dot_placement = FindPlacement(config, 13);
    Check(dot_placement != nullptr,
          "selected TensorDot graph should report graph-op backend placement");
    Check(dot_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "selected TensorDot graph op should be reported on the ArrayFire backend");
    Check(dot_placement->reason_code ==
              cyxwiz::BackendPlacementReason::GraphRuntimeArrayFire,
          "selected TensorDot graph op should use the graph-runtime ArrayFire reason");
    Check(dot_placement->explanation.find("graph backward") != std::string::npos,
          "selected TensorDot graph op should keep backward policy visible");
    Check(dot_placement->suggested_action.find("focused benchmarks") != std::string::npos,
          "selected TensorDot graph op should require benchmarks before speed claims");

    auto compare = Node(11,
                        gui::NodeType::TensorCompare,
                        "Runtime Compare",
                        {Pin(1101, gui::PinType::Tensor, "A", true),
                         Pin(1102, gui::PinType::Tensor, "B", true)},
                        {Pin(1103, gui::PinType::Tensor, "Mask", false)});
    compare.parameters["op"] = "==";

    nodes = {data, abs, compare, loss, optimizer};
    links = {
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 11, 1101),
        Link(3, 1, 101, 11, 1102),
        Link(4, 11, 1103, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected training path with two-input TensorCompare should compile");
    Check(!HasIssueText(config, "disconnect input B"),
          "two-input TensorCompare should not use scalar-only compiler error");
    Check(config.graph_op_node_ids.size() == 1,
          "selected TensorCompare graph should record one graph runtime op");
    Check(HasGraphOpId(config, 11),
          "selected TensorCompare graph should record the TensorCompare node id");
    Check(config.layers.size() == 1,
          "selected TensorCompare graph should still extract only the unary tensor layer");
    Check(HasPlanNode(config.graph_plan, 11),
          "graph plan should include selected TensorCompare node");
    const auto* compare_placement = FindPlacement(config, 11);
    Check(compare_placement != nullptr,
          "selected TensorCompare graph should report graph-op backend placement");
    Check(compare_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "selected TensorCompare graph op should be reported on the ArrayFire backend");
    Check(compare_placement->reason_code ==
              cyxwiz::BackendPlacementReason::GraphRuntimeArrayFire,
          "selected TensorCompare graph op should use the graph-runtime ArrayFire reason");

    auto logical = Node(12,
                        gui::NodeType::TensorLogicalMask,
                        "Runtime Logical",
                        {Pin(1201, gui::PinType::Tensor, "A", true),
                         Pin(1202, gui::PinType::Tensor, "B", true)},
                        {Pin(1203, gui::PinType::Tensor, "Mask", false)});
    logical.parameters["op"] = "and";

    nodes = {data, abs, logical, loss, optimizer};
    links = {
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 12, 1201),
        Link(3, 1, 101, 12, 1202),
        Link(4, 12, 1203, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "selected training path with two-input TensorLogicalMask should compile");
    Check(!HasIssueText(config, "disconnect input B"),
          "two-input TensorLogicalMask should not use unary-only compiler error");
    Check(config.graph_op_node_ids.size() == 1,
          "selected TensorLogicalMask graph should record one graph runtime op");
    Check(HasGraphOpId(config, 12),
          "selected TensorLogicalMask graph should record the TensorLogicalMask node id");
    Check(config.layers.size() == 1,
          "selected TensorLogicalMask graph should still extract only the unary tensor layer");
    const auto* logical_placement = FindPlacement(config, 12);
    Check(logical_placement != nullptr,
          "selected TensorLogicalMask graph should report graph-op backend placement");
    Check(logical_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "selected TensorLogicalMask graph op should be reported on the ArrayFire backend");
    Check(logical_placement->reason_code ==
              cyxwiz::BackendPlacementReason::GraphRuntimeArrayFire,
          "selected TensorLogicalMask graph op should use the graph-runtime ArrayFire reason");

    auto binary_loss = Node(14,
                            gui::NodeType::BCELoss,
                            "Binary Loss",
                            {Pin(1401, gui::PinType::Tensor, "Predictions", true),
                             Pin(1402, gui::PinType::Labels, "Targets", true)},
                            {Pin(1403, gui::PinType::Loss, "Loss", false)});

    auto binary_dense = dense;
    binary_dense.parameters["units"] = "2";

    nodes = {data, binary_dense, binary_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 14, 1401),
        Link(3, 1, 102, 14, 1402),
        Link(4, 14, 1403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "BCE loss with two prediction outputs should be invalid");
    Check(HasIssueText(config, "requires a single prediction output"),
          "BCE loss should report binary output-size mismatch");

    binary_dense.parameters["units"] = "1";
    nodes = {data, binary_dense, binary_loss, optimizer};

    // BCE Loss takes probabilities: one raw score is refused (TOFIX242 2.7a;
    // PyTorch refuses an input outside [0, 1]).
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid && HasIssueText(config, cyxwiz::IssueLevel::Error, "BCE Loss takes probabilities"),
          "BCE loss on one raw score is refused, naming the Sigmoid it needs");
    Check(!HasIssueText(config, "requires a single prediction output"),
          "BCE loss on one raw score reports no output-size mismatch");

    auto binary_sigmoid = Node(15,
                               gui::NodeType::Sigmoid,
                               "Binary Sigmoid",
                               {Pin(1501, gui::PinType::Tensor, "Input", true)},
                               {Pin(1502, gui::PinType::Tensor, "Output", false)});
    const std::vector<gui::NodeLink> sigmoid_links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 15, 1501),
        Link(3, 15, 1502, 14, 1401),
        Link(4, 1, 102, 14, 1402),
        Link(5, 14, 1403, 5, 501),
    };
    config = compiler.Compile({data, binary_dense, binary_sigmoid, binary_loss, optimizer}, sigmoid_links, true);
    Check(config.is_valid,
          "BCE loss with one prediction output should compile");
    Check(!HasIssueText(config, "requires a single prediction output"),
          "BCE loss should not report output-size mismatch for one output");

    // The graphs below read one raw score: BCE with Logits, the loss that
    // takes it.
    binary_loss.type = gui::NodeType::BCEWithLogits;
    config = compiler.Compile({data, binary_dense, binary_loss, optimizer}, links, true);
    Check(config.is_valid, "BCE with Logits on one raw score compiles");

    std::shared_ptr<arrow::Array> sensor_a;
    std::shared_ptr<arrow::Array> sensor_b;
    std::shared_ptr<arrow::Array> class_label;
    arrow::FloatBuilder sensor_a_builder;
    arrow::Int64Builder sensor_b_builder;
    arrow::StringBuilder class_builder;
    for (int row = 0; row < 64; ++row) {
        (void)sensor_a_builder.Append(static_cast<float>(row));
        (void)sensor_b_builder.Append(row);
        (void)class_builder.Append("negative");
    }
    Check(sensor_a_builder.Finish(&sensor_a).ok() &&
              sensor_b_builder.Finish(&sensor_b).ok() &&
              class_builder.Finish(&class_label).ok(),
          "schema-contract arrays should build");
    auto schema_contract_table = arrow::Table::Make(
        arrow::schema({
            arrow::field("sensor_a", arrow::float32()),
            arrow::field("class", arrow::utf8()),
            arrow::field("sensor_b", arrow::int64()),
        }),
        {sensor_a, class_label, sensor_b});
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        schema_contract_table, "compiler_schema_contract");

    {
        // A text Data Input names its label in text_label_column only (the
        // starters and the dialog's text Label column): it is the graph's
        // label, read from the raw table, so a Text Tokenizer's y is found
        // as the label at run time (it was no label: y trained as a feature).
        arrow::StringBuilder texts, statuses;
        for (const char* t : {"calm day", "bad night", "fine"}) (void)texts.Append(t);
        for (const char* s : {"Normal", "Anxiety", "Normal"}) (void)statuses.Append(s);
        std::shared_ptr<arrow::Array> text_array, status_array;
        (void)texts.Finish(&text_array);
        (void)statuses.Finish(&status_array);
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(
            arrow::Table::Make(arrow::schema({arrow::field("statement", arrow::utf8()),
                                              arrow::field("status", arrow::utf8())}),
                               {text_array, status_array}),
            "compiler_text_label");
        auto text_label_data = data;
        text_label_data.parameters["dataset_name"] = "compiler_text_label";
        text_label_data.parameters["file_category"] = "text";
        text_label_data.parameters["text_column"] = "statement";
        text_label_data.parameters["text_label_column"] = "status";
        const auto text_config = compiler.Compile({text_label_data, binary_dense, binary_loss, optimizer}, links, true);
        Check(text_config.dataset_roles.train.label_column == "status" &&
                  text_config.target.origin == cyxwiz::TargetOrigin::DatasetColumn &&
                  text_config.target.primary_column == "status",
              "a text Data Input's text_label_column is the graph's label (got '" +
                  text_config.dataset_roles.train.label_column + "')");
        // Its features come from the Text Tokenizer, not the raw table's
        // number columns (a table of texts has none).
        Check(!HasIssueText(text_config, "no numeric feature columns"),
              "a text table's features are not counted from its raw columns");
    }

    const std::string schema_contract_name = "compiler_schema_contract";
    const std::string parquet_contract_name =
        schema_contract_name + "_parquet";
    auto schema_contract_dataset =
        cyxwiz::DataRegistry::Instance().GetArrowDataset(
            schema_contract_name);
    Check(schema_contract_dataset != nullptr, schema_contract_name);
    std::string parquet_file_name = parquet_contract_name;
    parquet_file_name += std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    parquet_file_name += ".parquet";
    const auto parquet_manifest_path =
        std::filesystem::temp_directory_path() / parquet_file_name;
    Check(schema_contract_dataset->ExportParquet(
              parquet_manifest_path.string()),
          parquet_contract_name);
    auto parquet_manifest_dataset = cyxwiz::ParquetBackedDataset::Open(
        parquet_manifest_path.string(), parquet_contract_name);
    Check(parquet_manifest_dataset != nullptr, parquet_contract_name);
    cyxwiz::DataRegistry::Instance().RegisterParquetBacked(
        parquet_contract_name, parquet_manifest_dataset);

    auto schema_data = data;
    schema_data.parameters["dataset_name"] = "compiler_schema_contract";
    schema_data.parameters["file_category"] = "tabular";
    // Label "(none)": no label, never the `class` column by its name.
    schema_data.parameters["label_column"] = "";
    CheckNoLabelIsNoLabel(schema_data, binary_dense, binary_loss, optimizer, links);
    // The chosen label compiles.
    schema_data.parameters["label_column"] = "class";
    nodes = {schema_data, binary_dense, binary_loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "a registered tabular schema with its label chosen should compile");
    Check(config.input_size == 2 && config.input_shape == std::vector<size_t>{2},
          "compiler input width must match the two numeric batch features");
    Check(config.dataset_roles.train.label_column == "class" && config.target.primary_column == "class",
          "the compiled label is the chosen `class` column");
    Check(!HasIssueText(config, "Auto-resolved label column"),
          "a chosen label is not reported as resolved by its name");
    CheckWeightColumnWarned(schema_data, {binary_dense, binary_loss, optimizer}, links);

    auto generated_target_table = arrow::Table::Make(
        arrow::schema({arrow::field("MT_320", arrow::float32())}),
        {sensor_a});
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        generated_target_table, "compiler_generated_target");

    auto forecast_data = Node(
        30,
        gui::NodeType::DataInput,
        "Forecast Source",
        {},
        {Pin(3001, gui::PinType::Dataset, "Dataset", false)});
    forecast_data.parameters["dataset_name"] = "compiler_generated_target";
    forecast_data.parameters["file_category"] = "timeseries";
    forecast_data.parameters["label_column"] = "";

    auto forecast_window = Node(
        31,
        gui::NodeType::TimeSeriesWindow,
        "Forecast Window",
        {Pin(3101, gui::PinType::Dataset, "Data", true)},
        {Pin(3102, gui::PinType::Dataset, "Windowed", false)});
    forecast_window.parameters["value_col"] = "MT_320";
    forecast_window.parameters["input_width"] = "2";
    forecast_window.parameters["label_width"] = "2";

    auto forecast_loader = Node(
        32,
        gui::NodeType::DataLoader,
        "Forecast Loader",
        {Pin(3201, gui::PinType::Dataset, "Dataset", true)},
        {Pin(3202, gui::PinType::Tensor, "Features", false),
         Pin(3203, gui::PinType::Labels, "Labels", false)});

    auto forecast_dense = Node(
        33,
        gui::NodeType::Dense,
        "Forecast Head",
        {Pin(3301, gui::PinType::Tensor, "Input", true)},
        {Pin(3302, gui::PinType::Tensor, "Output", false)});
    forecast_dense.parameters["units"] = "2";

    auto forecast_loss = Node(
        34,
        gui::NodeType::MSELoss,
        "Forecast Loss",
        {Pin(3401, gui::PinType::Tensor, "Predictions", true),
         Pin(3402, gui::PinType::Labels, "Targets", true)},
        {Pin(3403, gui::PinType::Loss, "Loss", false)});

    auto forecast_optimizer = Node(
        35,
        gui::NodeType::Adam,
        "Forecast Adam",
        {Pin(3501, gui::PinType::Loss, "Loss", true)},
        {});

    nodes = {forecast_data, forecast_window, forecast_loader, forecast_dense,
             forecast_loss, forecast_optimizer};
    links = {
        Link(300, 30, 3001, 31, 3101),
        Link(301, 31, 3102, 32, 3201),
        Link(302, 32, 3202, 33, 3301),
        Link(303, 33, 3302, 34, 3401),
        Link(304, 32, 3203, 34, 3402),
        Link(305, 34, 3403, 35, 3501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.target.required_by_objective,
          "MSE objective should declare that it requires targets");
    Check(config.target.origin == cyxwiz::TargetOrigin::GraphGenerated,
          "TimeSeriesWindow should resolve graph-generated target provenance");
    Check(config.target.producer_node_id == 31 &&
              config.target.primary_column == "y" &&
              config.target.width == 2,
          "generated target contract should retain producer, column, and width");
    Check(!HasIssueCode(config,
                        cyxwiz::errors::Data::RequiredLabelColumnMissing),
          "generated forecast targets should suppress raw-label errors");
    CheckWindowedSeriesWithoutFeatureColumns(nodes, links);

    auto target_scaler = Node(
        36,
        gui::NodeType::StandardScaler,
        "Forecast Target Scaler",
        {Pin(3601, gui::PinType::Dataset, "Data", true)},
        {Pin(3602, gui::PinType::Dataset, "Scaled", false)});
    target_scaler.parameters["columns"] = "y,y_1";
    target_scaler.parameters["label_col"] = "";
    target_scaler.parameters["exclude_columns"] = "";
    target_scaler.parameters["with_mean"] = "true";
    target_scaler.parameters["with_std"] = "true";
    target_scaler.parameters["transform_role"] = "regression_target";
    target_scaler.parameters["operation_mode"] = "transform_only";
    target_scaler.parameters["state_path"] = "fitted-target-state.json";

    nodes = {forecast_data, forecast_window, target_scaler, forecast_loader,
             forecast_dense, forecast_loss, forecast_optimizer};
    links = {
        Link(300, 30, 3001, 31, 3101),
        Link(301, 31, 3102, 36, 3601),
        Link(306, 36, 3602, 32, 3201),
        Link(302, 32, 3202, 33, 3301),
        Link(303, 33, 3302, 34, 3401),
        Link(304, 32, 3203, 34, 3402),
        Link(305, 34, 3403, 35, 3501),
    };
    config = compiler.Compile(nodes, links, true);
    Check(!HasIssueText(config, "Regression target scaler Columns"),
          "ordered Train-fitted target columns should satisfy compilation");
    Check(config.regression_target_transform.enabled &&
              config.regression_target_transform.target_columns ==
                  std::vector<std::string>({"y", "y_1"}) &&
              config.regression_target_transform.state_path ==
                  "fitted-target-state.json",
          "compiler should preserve the target inverse-transform contract");
    Check(HasIssueText(config, cyxwiz::IssueLevel::Info,
                       "original target units"),
          "compiler should disclose original-unit regression metrics");

    target_scaler.parameters["columns"] = "y_1,y";
    nodes = {forecast_data, forecast_window, target_scaler, forecast_loader,
             forecast_dense, forecast_loss, forecast_optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "reordered target scaler columns should fail compilation");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::LabelOutputShapeMismatch),
          "target scaler order mismatch should expose the shape error code");

    schema_data.parameters["label_column"] = "missing_label";
    nodes = {schema_data, binary_dense, binary_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 14, 1401),
        Link(3, 1, 102, 14, 1402),
        Link(4, 14, 1403, 5, 501),
    };
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "an explicit label absent from the registered schema should block training");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Data::RequiredLabelColumnMissing),
          "missing explicit label should expose the stable data error code");

    auto second_head = Node(19,
                            gui::NodeType::Dense,
                            "Second Head",
                            {Pin(1901, gui::PinType::Tensor, "Input", true)},
                            {Pin(1902, gui::PinType::Tensor, "Output", false)});
    second_head.parameters["units"] = "1";

    auto second_loss = Node(22,
                            gui::NodeType::MSELoss,
                            "Auxiliary Loss",
                            {Pin(2201, gui::PinType::Tensor, "Predictions", true),
                             Pin(2202, gui::PinType::Labels, "Targets", true)},
                            {Pin(2203, gui::PinType::Loss, "Loss", false)});

    nodes = {data, dense, second_head, loss, second_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 1, 101, 19, 1901),
        Link(3, 2, 202, 4, 401),
        Link(4, 19, 1902, 22, 2201),
        Link(5, 1, 102, 4, 402),
        Link(6, 1, 102, 22, 2202),
        Link(7, 4, 403, 5, 501),
        Link(8, 22, 2203, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    // Several losses train on their weighted sum (TOFIX251 251.15); two on
    // the same labels give them one width (test_graph_compiler_multi_loss).
    Check(!config.is_valid,
          "two losses on the labels at two widths should be invalid");
    Check(HasIssueText(config, "The prediction of 'Auxiliary Loss' gives 1 values a row, and that of 'Loss' gives 2 "
                               "for the same labels: give both the labels' width"),
          "two losses on the labels at two widths should name both");
    Check(!HasIssueText(config, "exactly one dataset-reachable loss node"),
          "several losses are no longer refused as such");

    auto second_data = Node(23,
                            gui::NodeType::DataInput,
                            "Positive Data",
                            {},
                            {Pin(2301, gui::PinType::Tensor, "Data", false),
                             Pin(2302, gui::PinType::Labels, "Labels", false)});
    second_data.parameters["dataset_name"] = "positive_dataset";

    nodes = {data, second_data, dense, second_head, add, loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 23, 2301, 19, 1901),
        Link(3, 2, 202, 9, 901),
        Link(4, 19, 1902, 9, 902),
        Link(5, 9, 903, 4, 401),
        Link(6, 1, 102, 4, 402),
        Link(7, 23, 2302, 4, 402),
        Link(8, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "multi-input graph with two dataset sources feeding one loss should be invalid");
    Check(HasIssueText(config, "Rows of two files are not joined"),
          "multi-input graph should report single dataset-source training contract");
    Check(HasIssueText(config, "give several inputs from one Data Input (a paired speech set has one pin per part)"),
          "multi-input graph should point to one Data Input's several pins");

    // A second Data Input into a Linear Projection's Matrix pin is that
    // step's parameters, not training rows (TOFIX129 D9): no second source.
    auto projection = Node(70,
                           gui::NodeType::LinearProjection,
                           "Project",
                           {Pin(7001, gui::PinType::Dataset, "Data", true), Pin(7002, gui::PinType::Dataset, "Matrix", true)},
                           {Pin(7003, gui::PinType::Dataset, "Transformed", false)});
    nodes = {data, second_data, projection, dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 70, 7001),
        Link(2, 23, 2301, 70, 7002),
        Link(3, 70, 7003, 2, 201),
        Link(4, 2, 202, 4, 401),
        Link(5, 1, 102, 4, 402),
        Link(6, 4, 403, 5, 501),
    };
    config = compiler.Compile(nodes, links, true);
    Check(!HasIssueText(config, "Rows of two files are not joined"),
          "a Data Input into Linear Projection's Matrix pin is not a second dataset source");

    auto role_train = Node(
        60,
        gui::NodeType::DataInput,
        "Role Train Data",
        {},
        {Pin(6001, gui::PinType::Dataset, "Dataset", false)});
    role_train.parameters["dataset_name"] = "role_train_dataset";
    role_train.parameters["dataset_role"] = "test";
    role_train.parameters["label_column"] = "label";
    role_train.parameters["shape"] = "[1]";

    auto role_test = Node(
        61,
        gui::NodeType::DataInput,
        "Role Test Data",
        {},
        {Pin(6101, gui::PinType::Dataset, "Dataset", false)});
    role_test.parameters["dataset_name"] = "role_test_dataset";
    role_test.parameters["dataset_role"] = "train";
    role_test.parameters["label_column"] = "label";
    role_test.parameters["shape"] = "[1]";

    auto role_split = Node(
        62,
        gui::NodeType::DataSplit,
        "Role-Aware Split",
        {Pin(6201, gui::PinType::Dataset, "Training Dataset", true),
         Pin(6202, gui::PinType::Dataset, "Validation Dataset", false),
         Pin(6203, gui::PinType::Dataset, "Test Dataset", false)},
        {Pin(6204, gui::PinType::Dataset, "Partitions", false)});
    role_split.parameters["train_ratio"] = "0.8";
    role_split.parameters["val_ratio"] = "0.1";
    role_split.parameters["test_ratio"] = "0.1";
    role_split.inputs[1].is_required = false;
    role_split.inputs[2].is_required = false;

    auto role_loader = Node(
        63,
        gui::NodeType::DataLoader,
        "Role-Aware Loader",
        {Pin(6301, gui::PinType::Dataset, "Partitions", true)},
        {Pin(6302, gui::PinType::Tensor, "Data", false),
         Pin(6303, gui::PinType::Labels, "Labels", false)});

    nodes = {role_train, role_test, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    links = {
        Link(1, 60, 6001, 62, 6201),
        Link(2, 61, 6101, 62, 6203),
        Link(3, 62, 6204, 63, 6301),
        Link(4, 63, 6302, 2, 201),
        Link(5, 2, 202, 14, 1401),
        Link(6, 63, 6303, 14, 1402),
        Link(7, 14, 1403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "Train plus role-matched external Test should compile");
    Check(!HasIssueText(config, "Rows of two files are not joined"),
          "role-matched external Test must not be treated as a second Train source");
    Check(config.dataset_roles.train.dataset_name == "role_train_dataset" &&
              config.dataset_roles.test.dataset_name == "role_test_dataset" &&
              config.dataset_roles.test.externally_supplied,
          "named Data Split pins must override stale Data Input role hints");
    Check(std::fabs(config.train_ratio - 0.9f) < 0.0001f &&
              std::fabs(config.val_ratio - 0.1f) < 0.0001f &&
              std::fabs(config.test_ratio) < 0.0001f,
          "external Test must reclaim its derived split share for Train while preserving Validation");
    Check(config.dataset_roles.policy.seed == 42 &&
              config.dataset_roles.policy.stratified == false &&
              config.dataset_roles.policy.train_ratio == config.train_ratio &&
              config.dataset_roles.manifest.test_origin ==
                  cyxwiz::PartitionOrigin::External &&
              config.dataset_roles.manifest.dev_origin ==
                  cyxwiz::PartitionOrigin::Derived,
          "typed partition policy and manifest origins must reflect topology");

    auto role_transform = Node(
        65,
        gui::NodeType::StandardScaler,
        "Training Dataset Transform",
        {Pin(6501, gui::PinType::Dataset, "Data", true)},
        {Pin(6502, gui::PinType::Dataset, "Scaled", false)});

    nodes = {role_train, role_transform, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    links = {
        Link(1, 60, 6001, 65, 6501),
        Link(2, 65, 6502, 62, 6201),
        Link(3, 62, 6204, 63, 6301),
        Link(4, 63, 6302, 2, 201),
        Link(5, 2, 202, 14, 1401),
        Link(6, 63, 6303, 14, 1402),
        Link(7, 14, 1403, 5, 501),
    };
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "Dataset-preserving preprocessing before Data Split should compile");
    Check(!HasIssueCode(config, cyxwiz::errors::Compiler::LearnsFromEveryRow),
          "a scaler learns from the Train rows: no every-row warning");
    Check(config.dataset_roles.train.dataset_name == "role_train_dataset" &&
              config.dataset_roles.train.source_node_id == role_train.id,
          "Data Split should resolve Data Input through a Dataset transform");
    Check(!HasIssueText(config, "Training role must originate"),
          "valid Dataset preprocessing must not obscure the Training source");
    Check(!config.training_data_needs_pipeline_run,
          "an operator-only Training path is prepared without a pipeline run");

    // SQL / Text Clean / Filter Rows run only in the pipeline run: training
    // trains on that run's result (TOFIX178 S0-e).
    auto run_step = Node(
        66,
        gui::NodeType::FilterRows,
        "Keep Rows",
        {Pin(6601, gui::PinType::Dataset, "Data", true)},
        {Pin(6602, gui::PinType::Dataset, "Filtered", false)});
    nodes = {role_train, run_step, role_transform, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    auto run_links = links;
    run_links[0] = Link(1, 60, 6001, 66, 6601);
    run_links.push_back(Link(8, 66, 6602, 65, 6501));
    config = compiler.Compile(nodes, run_links, true);
    Check(config.is_valid, "a Filter Rows step before the Data Split compiles: " + config.error_message);
    Check(config.training_data_needs_pipeline_run,
          "a pipeline-run step on the Training path asks for the pipeline run");
    Check(config.dataset_roles.train.source_node_id == role_train.id,
          "the Training source is still the Data Input behind the run step");

    CheckLabelMadeBySteps(role_train,
                          {run_step, role_transform, role_split, role_loader, binary_dense, binary_loss, optimizer},
                          {role_transform, role_split, role_loader, binary_dense, binary_loss, optimizer},
                          run_links, links);

    auto false_dataset_transform = Node(
        67,
        gui::NodeType::DataOutput,
        "Non-materializer Dataset Node",
        {Pin(6701, gui::PinType::Dataset, "Data", true)},
        {Pin(6702, gui::PinType::Dataset, "Dataset", false)});
    nodes = {role_train, false_dataset_transform, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    links[0] = Link(1, 60, 6001, 67, 6701);
    links[1] = Link(2, 67, 6702, 62, 6201);
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid &&
              HasIssueText(config, "Training role must originate"),
          "Dataset-shaped nodes without a materializer owner must not hide "
          "the Data Split source contract");

    // A supplied Test input goes through the Training branch's steps; steps of
    // its own are refused (TOFIX178 S0-g4).
    nodes = {role_train, role_test, run_step, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    config = compiler.Compile(nodes, {
        Link(1, 60, 6001, 62, 6201),
        Link(2, 61, 6101, 66, 6601),
        Link(3, 66, 6602, 62, 6203),
        Link(4, 62, 6204, 63, 6301),
        Link(5, 63, 6302, 2, 201),
        Link(6, 2, 202, 14, 1401),
        Link(7, 63, 6303, 14, 1402),
        Link(8, 14, 1403, 5, 501)}, true);
    Check(!config.is_valid && HasIssueText(config, "Test input goes through the Training branch's steps"),
          "a step on the Test input is refused with its reason");
    CheckEveryRowStepWarned(role_train, run_step,
                            {role_split, role_loader, binary_dense, binary_loss, optimizer});
    CheckLabelsStayOutOfModel(role_train, role_split, role_loader, binary_dense, binary_loss, optimizer);

    auto role_dev = Node(
        64,
        gui::NodeType::DataInput,
        "Role Validation Data",
        {},
        {Pin(6401, gui::PinType::Dataset, "Dataset", false)});
    role_dev.parameters["dataset_name"] = "role_dev_dataset";
    role_dev.parameters["dataset_role"] = "train";
    role_dev.parameters["label_column"] = "label";
    role_dev.parameters["shape"] = "[1]";

    nodes = {role_train, role_dev, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    links = {
        Link(1, 60, 6001, 62, 6201),
        Link(2, 64, 6401, 62, 6202),
        Link(3, 62, 6204, 63, 6301),
        Link(4, 63, 6302, 2, 201),
        Link(5, 2, 202, 14, 1401),
        Link(6, 63, 6303, 14, 1402),
        Link(7, 14, 1403, 5, 501),
    };
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid && config.dataset_roles.dev.IsSupplied() &&
              !config.dataset_roles.test.IsSupplied() &&
              std::fabs(config.train_ratio - 0.9f) < 0.0001f &&
              std::fabs(config.val_ratio) < 0.0001f &&
              std::fabs(config.test_ratio - 0.1f) < 0.0001f,
          "Train plus external Dev must preserve Dev and derive only Test from Train");
    Check(!HasIssueText(config, "Validation split is 0"),
          "a supplied Dev dataset must suppress the no-validation warning");

    nodes = {role_train, role_dev, role_test, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    links.insert(links.begin() + 2, Link(8, 61, 6101, 62, 6203));
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid && config.dataset_roles.dev.IsSupplied() &&
              config.dataset_roles.test.IsSupplied() &&
              std::fabs(config.train_ratio - 1.0f) < 0.0001f &&
              std::fabs(config.val_ratio) < 0.0001f &&
              std::fabs(config.test_ratio) < 0.0001f &&
              config.dataset_roles.policy.method ==
                  cyxwiz::PartitionSplitMethod::None,
          "external Train, Dev, and Test must be preserved without internal splitting");

    nodes = {role_train, role_test, role_split, role_loader,
             binary_dense, binary_loss, optimizer};
    links = {
        Link(1, 60, 6001, 62, 6201),
        Link(2, 61, 6101, 62, 6203),
        Link(3, 62, 6204, 63, 6301),
        Link(4, 63, 6302, 2, 201),
        Link(5, 2, 202, 14, 1401),
        Link(6, 63, 6303, 14, 1402),
        Link(7, 14, 1403, 5, 501),
    };

    links[1] = Link(2, 61, 6101, 62, 6201);
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "Test role wired to the Training Dataset pin should be invalid");
    Check(HasIssueText(config, "Rows of two files are not joined"),
          "misrouted Test role must retain the multi-source safety guard");

    links[1] = Link(2, 61, 6101, 62, 6203);
    links.push_back(Link(8, 61, 6101, 2, 201));
    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "Test role with an extra model-input branch should be invalid");
    Check(HasIssueText(config, "Rows of two files are not joined"),
          "every selected-path branch from Test must enter its named split pin");

    auto side_data = second_data;
    side_data.id = 24;
    side_data.name = "Side Data";
    side_data.outputs = {Pin(2401, gui::PinType::Tensor, "Data", false),
                         Pin(2402, gui::PinType::Labels, "Labels", false)};
    side_data.outputs[1].is_required = false;

    auto side_data_output = Node(25,
                                 gui::NodeType::Output,
                                 "Side Data Output",
                                 {Pin(2501, gui::PinType::Tensor, "Input", true)},
                                 {});

    nodes = {data, dense, loss, optimizer, side_data, side_data_output};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 4, 401),
        Link(3, 1, 102, 4, 402),
        Link(4, 4, 403, 5, 501),
        Link(5, 24, 2401, 25, 2501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "side dataset source outside selected loss path should not block compile");
    Check(!HasIssueText(config, "Rows of two files are not joined"),
          "side dataset source should not report multi-input training contract");

    config = compiler.Compile({data, dense, loss, optimizer},
                              {Link(1, 1, 101, 2, 201),
                               Link(2, 2, 202, 4, 401),
                               Link(3, 1, 102, 4, 402),
                               Link(4, 4, 403, 5, 501)},
                              true);
    Check(HasIssueText(config, "Check the data before a long training"),
          "training graph without reachable inspection gets the data-check note");

    auto profiler = Node(26,
                         gui::NodeType::DataProfiler,
                         "Data Profiler",
                         {Pin(2601, gui::PinType::Tensor, "Data", true)},
                         {});

    config = compiler.Compile({data, dense, loss, optimizer, profiler},
                              {Link(1, 1, 101, 2, 201),
                               Link(2, 2, 202, 4, 401),
                               Link(3, 1, 102, 4, 402),
                               Link(4, 4, 403, 5, 501),
                               Link(5, 1, 101, 26, 2601)},
                              true);
    Check(!HasIssueText(config, "Check the data before a long training"),
          "reachable DataProfiler should satisfy the data-check note");

    auto stratified_split = Node(27,
                                 gui::NodeType::DataSplit,
                                 "Stratified Split",
                                 {Pin(2701, gui::PinType::Tensor, "Data", true),
                                  Pin(2702, gui::PinType::Labels, "Labels", true)},
                                 {Pin(2703, gui::PinType::Tensor, "Train Data", false),
                                  Pin(2704, gui::PinType::Labels, "Train Labels", false)});
    stratified_split.parameters["train_ratio"] = "0.8";
    stratified_split.parameters["val_ratio"] = "0.1";
    stratified_split.parameters["test_ratio"] = "0.1";
    stratified_split.parameters["stratified"] = "true";

    auto balanced_loader = Node(31,
                                gui::NodeType::DataLoader,
                                "Balanced Loader",
                                {Pin(3101, gui::PinType::Tensor, "Input", true),
                                 Pin(3102, gui::PinType::Labels, "Labels", true)},
                                {Pin(3103, gui::PinType::Tensor, "Batch", false),
                                 Pin(3104, gui::PinType::Labels, "Labels", false)});
    balanced_loader.parameters["batch_size"] = "16";
    balanced_loader.parameters["balance_classes"] = "true";
    balanced_loader.parameters["balance_mode"] = "weighted_sampler";
    balanced_loader.parameters["balance_target"] = "max";

    auto weighted_loss = Node(32,
                              gui::NodeType::CrossEntropyLoss,
                              "Weighted Loss",
                              {Pin(3201, gui::PinType::Tensor, "Predictions", true),
                               Pin(3202, gui::PinType::Labels, "Targets", true)},
                              {Pin(3203, gui::PinType::Loss, "Loss", false)});
    weighted_loss.parameters["class_weight"] = "manual";
    weighted_loss.parameters["class_weights"] = "[1.0, 3.0]";
    weighted_loss.parameters["label_smoothing"] = "0.1";

    nodes = {data, stratified_split, balanced_loader, dense, weighted_loss, optimizer};
    links = {
        Link(1, 1, 101, 27, 2701),
        Link(2, 1, 102, 27, 2702),
        Link(3, 27, 2703, 31, 3101),
        Link(4, 27, 2704, 31, 3102),
        Link(5, 31, 3103, 2, 201),
        Link(6, 2, 202, 32, 3201),
        Link(7, 31, 3104, 32, 3202),
        Link(8, 32, 3203, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid && !HasIssueText(config, "reads the labels"),
          "supported imbalance parameters should compile (labels through a Split and a Loader stay on their Labels pins)");
    auto labels_into_dense = links;
    labels_into_dense[4] = Link(5, 31, 3104, 2, 201);
    config = compiler.Compile(nodes, labels_into_dense, true);
    Check(!config.is_valid && HasIssueText(config, "'Dense' reads the labels ('Balanced Loader' Labels)"),
          "the same Loader's Labels into the Dense are refused");
    config = compiler.Compile(nodes, links, true);
    Check(config.stratified,
          "compiler should preserve DataSplit.stratified=true in training config");
    Check(HasIssueText(config,
                       cyxwiz::IssueLevel::Info,
                       "resolves its named Dataset inputs"),
          "compiler should describe the modern Data Split partition contract");
    Check(!HasIssueText(config, "DataSplit.stratified=true is not implemented"),
          "compiler should not warn that implemented DataSplit stratification is ignored");
    Check(config.balance_classes,
          "compiler should preserve DataLoader balance_classes=true");
    Check(config.balance_mode == "weighted_sampler",
          "compiler should preserve DataLoader balance_mode");
    Check(config.balance_target == "max",
          "compiler should preserve DataLoader balance_target");
    Check(!HasIssueText(config, "DataLoader class-balancing parameters are present"),
          "compiler should not warn that implemented DataLoader balancing is ignored");
    Check(config.loss_params.at("class_weight") == "manual",
          "compiler should preserve CrossEntropy class_weight mode");
    Check(config.loss_params.at("class_weights") == "[1.0, 3.0]",
          "compiler should preserve CrossEntropy manual class weights");
    Check(config.loss_params.at("label_smoothing") == "0.1",
          "compiler should preserve CrossEntropy label_smoothing");
    Check(!HasIssueText(config, "Loss weighting parameters are present"),
          "compiler should not warn that supported loss weights are ignored");

    auto parquet_stratified_data = data;
    parquet_stratified_data.parameters["dataset_name"] =
        parquet_contract_name;
    // The table's label is chosen (no column is taken by its name).
    parquet_stratified_data.parameters["label_column"] = "class";
    nodes = {parquet_stratified_data, stratified_split, balanced_loader,
             dense, weighted_loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "supported Parquet imbalance graph should compile");
    Check(config.stratified,
          "requested Parquet stratification should remain visible");
    Check(!config.dataset_roles.policy.stratified &&
              config.dataset_roles.policy.method ==
                  cyxwiz::PartitionSplitMethod::Random &&
              !config.dataset_roles.manifest.stratified &&
              config.dataset_roles.manifest.split_method ==
                  cyxwiz::PartitionSplitMethod::Random,
          "Parquet manifest must record executed ratio slicing");
    cyxwiz::DataRegistry::Instance().UnregisterTabularDataset(
        parquet_contract_name);
    std::error_code parquet_remove_error;
    std::filesystem::remove(parquet_manifest_path, parquet_remove_error);

    auto invalid_weighted_loss = weighted_loss;
    invalid_weighted_loss.parameters["class_weights"] = "[1.0, 2.0, 3.0]";
    nodes = {data, dense, invalid_weighted_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 32, 3201),
        Link(3, 1, 102, 32, 3202),
        Link(4, 32, 3203, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "CrossEntropy manual class_weights length mismatch should be invalid");
    Check(HasIssueText(config, "class_weights size"),
          "class_weights length mismatch should report a clear diagnostic");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::LabelOutputShapeMismatch),
          "class_weights length mismatch should expose label/output code");

    auto invalid_smoothed_loss = weighted_loss;
    invalid_smoothed_loss.parameters["label_smoothing"] = "1.0";
    nodes = {data, dense, invalid_smoothed_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 32, 3201),
        Link(3, 1, 102, 32, 3202),
        Link(4, 32, 3203, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "CrossEntropy label_smoothing >= 1 should be invalid");
    Check(HasIssueText(config, "label_smoothing"),
          "invalid label_smoothing should report a clear diagnostic");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::InvalidParameter),
          "invalid label_smoothing should expose invalid-parameter code");

    auto focal_loss = Node(33,
                           gui::NodeType::FocalLoss,
                           "Focal Loss",
                           {Pin(3301, gui::PinType::Tensor, "Predictions", true),
                            Pin(3302, gui::PinType::Labels, "Targets", true)},
                           {Pin(3303, gui::PinType::Loss, "Loss", false)});
    focal_loss.parameters["alpha"] = "0.75";
    focal_loss.parameters["gamma"] = "1.5";
    nodes = {data, dense, focal_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 33, 3301),
        Link(3, 1, 102, 33, 3302),
        Link(4, 33, 3303, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "FocalLoss graph should compile as a supported classification loss");
    Check(config.loss_type == gui::NodeType::FocalLoss,
          "compiler should preserve FocalLoss type");
    Check(config.loss_params.at("alpha") == "0.75",
          "compiler should preserve FocalLoss alpha");
    Check(config.loss_params.at("gamma") == "1.5",
          "compiler should preserve FocalLoss gamma");
    Check(!config.preprocessing.has_onehot,
          "FocalLoss should keep integer class labels instead of one-hot labels");

    auto dice_loss = Node(34,
                          gui::NodeType::SoftDiceLoss,
                          "Soft Dice Loss",
                          {Pin(3401, gui::PinType::Tensor, "Predictions", true),
                           Pin(3402, gui::PinType::Tensor, "Targets", true)},
                          {Pin(3403, gui::PinType::Loss, "Loss", false)});
    dice_loss.parameters["smooth"] = "0.5";
    nodes = {data, dense, dice_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 34, 3401),
        Link(3, 1, 102, 34, 3402),
        Link(4, 34, 3403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "SoftDiceLoss graph should compile as a supported probability-mask loss");
    Check(config.loss_type == gui::NodeType::SoftDiceLoss,
          "compiler should preserve SoftDiceLoss type");
    Check(config.loss_params.at("smooth") == "0.5",
          "compiler should preserve SoftDice smooth");

    auto tversky_loss = Node(35,
                             gui::NodeType::TverskyLoss,
                             "Tversky Loss",
                             {Pin(3501, gui::PinType::Tensor, "Predictions", true),
                              Pin(3502, gui::PinType::Tensor, "Targets", true)},
                             {Pin(3503, gui::PinType::Loss, "Loss", false)});
    tversky_loss.parameters["alpha"] = "0.3";
    tversky_loss.parameters["beta"] = "0.7";
    tversky_loss.parameters["smooth"] = "0.5";
    nodes = {data, dense, tversky_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 35, 3501),
        Link(3, 1, 102, 35, 3502),
        Link(4, 35, 3503, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "TverskyLoss graph should compile as a supported probability-mask loss");
    Check(config.loss_type == gui::NodeType::TverskyLoss,
          "compiler should preserve TverskyLoss type");
    Check(config.loss_params.at("alpha") == "0.3",
          "compiler should preserve Tversky alpha");
    Check(config.loss_params.at("beta") == "0.7",
          "compiler should preserve Tversky beta");
    Check(config.loss_params.at("smooth") == "0.5",
          "compiler should preserve Tversky smooth");

    auto jaccard_loss = Node(36,
                             gui::NodeType::JaccardLoss,
                             "Jaccard Loss",
                             {Pin(3601, gui::PinType::Tensor, "Predictions", true),
                              Pin(3602, gui::PinType::Tensor, "Targets", true)},
                             {Pin(3603, gui::PinType::Loss, "Loss", false)});
    jaccard_loss.parameters["smooth"] = "0.5";
    nodes = {data, dense, jaccard_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 36, 3601),
        Link(3, 1, 102, 36, 3602),
        Link(4, 36, 3603, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "JaccardLoss graph should compile as a supported probability-mask loss");
    Check(config.loss_type == gui::NodeType::JaccardLoss,
          "compiler should preserve JaccardLoss type");
    Check(config.loss_params.at("smooth") == "0.5",
          "compiler should preserve Jaccard smooth");

    auto class_loss = Node(15,
                           gui::NodeType::CrossEntropyLoss,
                           "Class Loss",
                           {Pin(1501, gui::PinType::Tensor, "Predictions", true),
                            Pin(1502, gui::PinType::Labels, "Targets", true)},
                           {Pin(1503, gui::PinType::Loss, "Loss", false)});

    auto output = Node(16,
                       gui::NodeType::Output,
                       "Output",
                       {Pin(1601, gui::PinType::Tensor, "Input", true)},
                       {Pin(1602, gui::PinType::Tensor, "Predictions", false)});
    output.parameters["num_classes"] = "3";

    auto class_dense = dense;
    class_dense.parameters["units"] = "2";

    nodes = {data, class_dense, output, class_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 16, 1601),
        Link(3, 16, 1602, 15, 1501),
        Link(4, 1, 102, 15, 1502),
        Link(5, 15, 1503, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "CrossEntropy class count mismatch should be invalid");
    Check(HasIssueText(config, "class count"),
          "CrossEntropy loss should report class/output mismatch");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Compiler::LabelOutputShapeMismatch),
          "CrossEntropy class/output mismatch should expose stable code");

    output.parameters.clear();
    output.parameters["num_classes"] = "2";
    nodes = {data, class_dense, output, class_loss, optimizer};
    config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "Output canonical num_classes should be accepted");
    Check(config.preprocessing.num_classes == 2,
          "Output canonical num_classes should drive CrossEntropy class count");
    Check(!HasIssueText(config, "class count"),
          "Output canonical num_classes should satisfy class-count validation");

    auto sequence_tag_output = Node(
        18,
        gui::NodeType::SequenceTagOutput,
        "Sequence Tag Output",
        {Pin(1801, gui::PinType::Tensor, "Token Logits", true)},
        {Pin(1802, gui::PinType::Tensor, "Predictions", false)});
    sequence_tag_output.parameters["num_tags"] = "4";
    sequence_tag_output.parameters["decode_scheme"] = "BIO";
    sequence_tag_output.parameters["tag_vocab_file"] =
        "examples/cyxgraph/NER/generated/ner_tag_vocab.txt";

    class_dense.parameters["units"] = "4";
    nodes = {data, class_dense, sequence_tag_output, class_loss, optimizer};
    links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 18, 1801),
        Link(3, 18, 1802, 15, 1501),
        Link(4, 1, 102, 15, 1502),
        Link(5, 15, 1503, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(config.preprocessing.num_classes == 4,
          "SequenceTagOutput num_tags should drive CrossEntropy class count");
    Check(!HasIssueText(config, "class count"),
          "SequenceTagOutput num_tags should satisfy class-count validation");

    auto resize = Node(17,
                       gui::NodeType::Resize,
                       "Image Resize",
                       {Pin(1701, gui::PinType::Tensor, "Input", true)},
                       {Pin(1702, gui::PinType::Tensor, "Output", false)});
    resize.parameters["width"] = "64";
    resize.parameters["height"] = "64";

    nodes = {data, resize, dense, loss, optimizer};
    links = {
        Link(1, 1, 101, 17, 1701),
        Link(2, 17, 1702, 2, 201),
        Link(3, 2, 202, 4, 401),
        Link(4, 1, 102, 4, 402),
        Link(5, 4, 403, 5, 501),
    };

    config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "image preprocessing on a tabular data path should be invalid");
    Check(HasIssueText(config, "is for image data"),
          "compile should report preprocessing/domain mismatch");
    Check(HasIssueCode(config,
                       cyxwiz::errors::Data::ColumnTypeMismatch),
          "preprocessing/domain mismatch should expose data contract code");

    std::cout << "Graph compiler deferred node guard and graph plan passed\n";
    return 0;
}
