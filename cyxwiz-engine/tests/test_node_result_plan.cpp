// Plot node result lane plan (TOFIX134 P2 step 2.1): run only the nodes above
// the plot, read a loaded Data Input directly, and say plainly when a node
// above runs only inside training.
#include "../src/core/plot/node_result_plan.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <iostream>
#include <string>

using namespace cyxwiz;
using namespace cyxwiz::plot;
using gui::MLNode;
using gui::NodeLink;
using gui::NodeType;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

int next_pin = 1000;

MLNode Node(int id, NodeType type, const std::string& name, int inputs, int outputs) {
    MLNode n{};
    n.id = id;
    n.type = type;
    n.name = name;
    for (int i = 0; i < inputs; ++i) {
        gui::NodePin p{};
        p.id = next_pin++;
        p.is_input = true;
        n.inputs.push_back(p);
    }
    for (int i = 0; i < outputs; ++i) {
        gui::NodePin p{};
        p.id = next_pin++;
        n.outputs.push_back(p);
    }
    return n;
}

NodeLink Link(int id, const MLNode& from, int out, const MLNode& to, int in) {
    NodeLink l{};
    l.id = id;
    l.from_node = from.id;
    l.from_pin = from.outputs[static_cast<size_t>(out)].id;
    l.to_node = to.id;
    l.to_pin = to.inputs[static_cast<size_t>(in)].id;
    return l;
}
}  // namespace

int main() {
    // Data Input -> Filter Rows -> Plot, and Filter -> Dense (training) beside.
    MLNode input = Node(1, NodeType::DataInput, "Data Input", 0, 1);
    input.parameters["file_path"] = "mnist_784.csv";
    input.parameters["dataset_name"] = "mnist_784";
    MLNode filter = Node(2, NodeType::FilterRows, "Filter Rows", 1, 1);
    filter.parameters["condition"] = "class = 7";
    MLNode dense = Node(3, NodeType::Dense, "Dense", 1, 1);
    MLNode plot = Node(9, NodeType::DescribeStats, "Plot", 1, 0);  // stands in for the Plot node
    std::vector<MLNode> nodes = {input, filter, dense, plot};
    std::vector<NodeLink> links = {Link(1, input, 0, filter, 0), Link(2, filter, 0, dense, 0), Link(3, filter, 0, plot, 0)};
    const auto none_loaded = [](const std::string&) { return false; };

    NodeResultPlan p = PlanNodeResult(9, nodes, links, none_loaded);
    Check(p.state == NodeResultPlan::State::Run, "a runnable chain is run");
    Check(p.feeder_id == 2 && p.feeder_name == "Filter Rows", "the feeder is the node wired in");
    Check(p.run_node_count == 2, "only the two nodes above (not Dense, not the plot)");
    const auto j = nlohmann::json::parse(p.pipeline_json);
    Check(j["nodes"].size() == 2 && j["nodes"][0]["type"] == "DataInput" && j["nodes"][1]["type"] == "FilterRows",
          "pipeline types");
    Check(j["nodes"][1]["parameters"]["condition"] == "class = 7", "parameters kept");
    Check(j["links"].size() == 1 && j["links"][0]["start_node"] == 1 && j["links"][0]["end_node"] == 2 &&
              j["links"][0]["start_pin_index"] == 0 && j["links"][0]["end_pin_index"] == 0,
          "only the link inside the closure, with pin indices");

    // Staleness: an edit above changes the fingerprint; one beside does not.
    const std::string before = p.fingerprint;
    nodes[2].parameters["units"] = "256";  // Dense, not above the plot
    Check(PlanNodeResult(9, nodes, links, none_loaded).fingerprint == before, "an edit beside keeps the result");
    nodes[1].parameters["condition"] = "class = 3";
    Check(PlanNodeResult(9, nodes, links, none_loaded).fingerprint != before, "an edit above makes it out of date");

    // A loaded Data Input wired straight in is read directly.
    std::vector<NodeLink> direct = {Link(4, input, 0, plot, 0)};
    p = PlanNodeResult(9, nodes, direct, [](const std::string& n) { return n == "mnist_784"; });
    Check(p.state == NodeResultPlan::State::Loaded && p.dataset_name == "mnist_784", "loaded dataset read directly");
    p = PlanNodeResult(9, nodes, direct, none_loaded);
    Check(p.state == NodeResultPlan::State::Run && p.run_node_count == 1, "not loaded: the Data Input runs");

    // A node that runs only inside training blocks, and its input is offered.
    MLNode split = Node(4, NodeType::DataSplit, "Train/Val/Test Split", 1, 3);
    nodes.push_back(split);
    std::vector<NodeLink> via_split = {Link(5, input, 0, split, 0), Link(6, split, 0, plot, 0)};
    p = PlanNodeResult(9, nodes, via_split, none_loaded);
    Check(p.state == NodeResultPlan::State::Unavailable, "a split above cannot run");
    Check(p.reason == "Train/Val/Test Split runs only inside training, so its output cannot be plotted yet.",
          "the reason in words: " + p.reason);
    Check(p.alternative_id == 1 && p.alternative_name == "Data Input", "offer to plot its input");

    // A Data Input with no file says what to do (no run that fails).
    nodes[0].parameters.erase("file_path");
    p = PlanNodeResult(9, nodes, direct, none_loaded);
    Check(p.state == NodeResultPlan::State::Unavailable &&
              p.reason == "Data Input has no data yet: open it, choose a file or folder and Apply." &&
              p.alternative_id == -1,
          "Data Input without a file: " + p.reason);
    // An image folder plotted directly shows its images (TOFIX137): not
    // loaded yet, it says how to load it.
    nodes[0].parameters["folder_path"] = "examples/datasets/cats_dogs_sample";
    nodes[0].parameters["file_category"] = "image";
    p = PlanNodeResult(9, nodes, direct, none_loaded);
    Check(p.state == NodeResultPlan::State::Images && p.images_gallery && !p.images_loaded && p.image_input_id == 1 &&
              p.image_input_name == "Data Input" && p.dataset_name.empty() &&
              p.reason == "Data Input is not loaded: open it and Apply, then Refresh.",
          "image folder not loaded: " + p.reason);
    // Loaded: a gallery of its images (the lane reads their list for File list).
    nodes[0].parameters["dataset_name"] = "cats_dogs_sample";
    const auto images_loaded = [](const std::string& name) { return name == "cats_dogs_sample"; };
    p = PlanNodeResult(9, nodes, direct, images_loaded);
    Check(p.state == NodeResultPlan::State::Images && p.images_gallery && p.images_loaded &&
              p.dataset_name == "cats_dogs_sample" && p.reason.empty(),
          "loaded image folder: a gallery");
    {
        // Data Input (images) -> Resize -> Image Edges -> Horizontal Flip -> Conv2D.
        MLNode resize = Node(20, NodeType::Resize, "Resize 64", 1, 1);
        MLNode edges = Node(21, NodeType::ImageEdges, "Image Edges", 1, 1);
        edges.parameters["threshold1"] = "50";
        MLNode flip = Node(22, NodeType::HorizontalFlip, "Horizontal Flip", 1, 1);
        MLNode conv = Node(23, NodeType::Conv2D, "Conv 16", 1, 1);
        MLNode image_plot = Node(24, NodeType::Plot, "Plot: the edges", 1, 0);
        std::vector<MLNode> graph = {nodes[0], resize, edges, flip, conv, image_plot};
        std::vector<NodeLink> chain = {Link(30, nodes[0], 0, resize, 0), Link(31, resize, 0, edges, 0), Link(32, edges, 0, flip, 0),
                                       Link(33, flip, 0, conv, 0)};
        const auto plotting = [&](const MLNode& at) {
            std::vector<NodeLink> l = chain;
            l.push_back(Link(34, at, 0, image_plot, 0));
            return PlanNodeResult(24, graph, l, images_loaded);
        };
        p = plotting(edges);
        Check(p.state == NodeResultPlan::State::Images && !p.images_gallery && p.images_loaded && p.image_input_id == 1 &&
                  p.feeder_id == 21 && p.dataset_name == "cats_dogs_sample",
              "an image step: before and after on the Data Input's images");
        const std::string fingerprint = p.fingerprint;
        graph[2].parameters["threshold1"] = "80";
        Check(plotting(edges).fingerprint != fingerprint, "a step's setting changed: out of date");
        p = plotting(flip);
        Check(p.state == NodeResultPlan::State::Images && !p.images_gallery && p.feeder_id == 22, "a per-batch step too");
        p = plotting(resize);
        Check(p.state == NodeResultPlan::State::Images && p.feeder_id == 20, "the Resize too");
        p = PlanNodeResult(24, graph, [&] {
            std::vector<NodeLink> l = chain;
            l.push_back(Link(34, edges, 0, image_plot, 0));
            return l;
        }(), none_loaded);
        Check(p.state == NodeResultPlan::State::Images && !p.images_loaded &&
                  p.reason == "Data Input is not loaded: open it and Apply, then Refresh.",
              "images not loaded: " + p.reason);
        // A model layer keeps its message: it runs only inside training.
        p = plotting(conv);
        Check(p.state == NodeResultPlan::State::Unavailable && p.reason.find("Conv 16 runs only inside training") == 0 &&
                  p.alternative_id == 22,
              "a layer: " + p.reason);
        // A Dashboard reads tables only.
        graph[5].type = NodeType::Dashboard;
        p = plotting(edges);
        Check(p.state == NodeResultPlan::State::Unavailable && p.reason.find("Image Edges runs only inside training") == 0,
              "a Dashboard on an image step: " + p.reason);
        p = plotting(nodes[0]);
        Check(p.state == NodeResultPlan::State::Loaded && p.dataset_name == "cats_dogs_sample", "a Dashboard on the images: their list");
        graph[5].type = NodeType::Plot;
        // An image step over a table (no image Data Input) is as before.
        graph[0].parameters["file_category"] = "csv";
        p = plotting(edges);
        Check(p.state == NodeResultPlan::State::Unavailable, "an image step over a table: not images");
        // No images chosen yet.
        graph[0].parameters["file_category"] = "image";
        graph[0].parameters.erase("folder_path");
        p = PlanNodeResult(24, graph, [&] {
            std::vector<NodeLink> l = chain;
            l.push_back(Link(34, graph[0], 0, image_plot, 0));
            return l;
        }(), none_loaded);
        Check(p.state == NodeResultPlan::State::Images &&
                  p.reason == "Data Input has no images yet: open it, choose the image folder and Apply.",
              "no folder: " + p.reason);
    }
    nodes[0].parameters["file_category"] = "audio";
    p = PlanNodeResult(9, nodes, direct, none_loaded);
    Check(p.reason == "Data Input is a folder of recordings: open it and Apply, and the plot reads its list of recordings "
                      "(file, class, length, level).",
          "audio folder: " + p.reason);
    nodes[0].parameters["dataset_name"] = "digits_spoken";
    p = PlanNodeResult(9, nodes, direct, [](const std::string& name) { return name == "digits_spoken"; });
    Check(p.state == NodeResultPlan::State::Loaded && p.dataset_name == "digits_spoken", "a loaded folder of recordings is read as it is");
    nodes[0].parameters.erase("folder_path");
    nodes[0].parameters.erase("file_category");
    nodes[0].parameters["dataset_name"] = "mnist_784";
    nodes[0].parameters["file_path"] = "mnist_784.csv";

    // A trainer's Model pin (decision boundary): the Classic Model Predictor
    // that runs the model on other rows joins the run, with its Data Input.
    {
        MLNode train_in = Node(40, NodeType::DataInput, "Train rows", 0, 1);
        train_in.parameters["file_path"] = "moons_train.csv";
        MLNode svm = Node(41, NodeType::SVMClassifier, "SVM Classifier", 1, 2);
        svm.parameters["target_col"] = "label";
        svm.outputs[1].type = gui::PinType::Parameters;  // its Model output
        MLNode test_in = Node(42, NodeType::DataInput, "Test rows", 0, 1);
        test_in.parameters["file_path"] = "moons_test.csv";
        MLNode predictor = Node(43, NodeType::ClassicModelPredictor, "Classic Model Predictor", 2, 1);
        MLNode model_plot = Node(44, NodeType::DescribeStats, "Plot", 1, 0);
        std::vector<MLNode> g = {train_in, svm, test_in, predictor, model_plot};
        std::vector<NodeLink> l = {Link(50, train_in, 0, svm, 0), Link(51, svm, 1, predictor, 1), Link(52, test_in, 0, predictor, 0),
                                   Link(53, svm, 1, model_plot, 0)};
        p = PlanNodeResult(44, g, l, none_loaded);
        Check(p.state == NodeResultPlan::State::Run && p.model && p.feeder_pin == 1, "the Model pin is a model");
        Check(p.model_target == "label" && p.test_id == 43 && p.test_name == "Classic Model Predictor" && !p.image_data,
              "the predictor is the model's test");
        Check(p.test_prediction == "prediction", "the predictor's prediction column, by default");
        g[3].parameters["prediction_col"] = "svm_says";
        Check(PlanNodeResult(44, g, l, none_loaded).test_prediction == "svm_says", "the predictor's own prediction column");
        g[3].parameters.erase("prediction_col");
        const auto mj = nlohmann::json::parse(p.pipeline_json);
        Check(p.run_node_count == 4 && mj["nodes"].size() == 4 && mj["links"].size() == 3, "the test and its Data Input run too");
        const std::string with_test = p.fingerprint;
        // The test's input changes: the plot's data is out of date.
        g[2].parameters["file_path"] = "other_test.csv";
        Check(PlanNodeResult(44, g, l, none_loaded).fingerprint != with_test, "an edit above the test changes the fingerprint");
        // A test whose input has no file cannot run: the model still plots, without it.
        g[2].parameters.erase("file_path");
        p = PlanNodeResult(44, g, l, none_loaded);
        Check(p.state == NodeResultPlan::State::Run && p.test_id == -1 && p.run_node_count == 2, "no runnable test: the model alone");
        // Rows from images: the plan says so.
        g[0].parameters["file_category"] = "image";
        Check(PlanNodeResult(44, g, l, none_loaded).image_data, "an image Data Input above the model");
        // The predictor's Data input (not its Model input) is no test.
        l[1] = Link(51, svm, 1, predictor, 0);
        g[0].parameters.erase("file_category");
        g[2].parameters["file_path"] = "moons_test.csv";
        Check(PlanNodeResult(44, g, l, none_loaded).test_id == -1, "only the Model input makes a test");
    }

    // A Standard Scaler fits on the training rows before the model, its
    // Transform Only copy on the test rows (TOFIX253): the plan names the
    // step, the rows before it, and the test rows before the copy.
    {
        MLNode train_in = Node(60, NodeType::DataInput, "Train rows", 0, 1);
        train_in.parameters["file_path"] = "segments_train.csv";
        MLNode scaler = Node(61, NodeType::StandardScaler, "Standard Scaler", 1, 2);
        scaler.outputs[1].type = gui::PinType::State;
        scaler.parameters["columns"] = "visits,basket_size";
        MLNode svm = Node(62, NodeType::SVMClassifier, "SVM Classifier", 1, 2);
        svm.outputs[1].type = gui::PinType::Parameters;
        MLNode test_in = Node(63, NodeType::DataInput, "Test rows", 0, 1);
        test_in.parameters["file_path"] = "segments_test.csv";
        MLNode apply = Node(64, NodeType::StandardScaler, "Standard Scaler (test)", 2, 1);
        apply.inputs[1].type = gui::PinType::State;
        apply.parameters["operation_mode"] = "transform_only";
        MLNode predictor = Node(65, NodeType::ClassicModelPredictor, "Classic Model Predictor", 2, 1);
        MLNode model_plot = Node(66, NodeType::DescribeStats, "Plot", 1, 0);
        std::vector<MLNode> g = {train_in, scaler, svm, test_in, apply, predictor, model_plot};
        std::vector<NodeLink> l = {Link(70, train_in, 0, scaler, 0), Link(71, scaler, 0, svm, 0),
                                   Link(72, test_in, 0, apply, 0),  Link(73, scaler, 1, apply, 1),
                                   Link(74, apply, 0, predictor, 0), Link(75, svm, 1, predictor, 1),
                                   Link(76, svm, 1, model_plot, 0)};
        p = PlanNodeResult(66, g, l, none_loaded);
        Check(p.model_steps.size() == 1 && p.model_steps[0].id == 61 && p.model_steps[0].name == "Standard Scaler" &&
                  p.model_steps[0].parameters.at("columns") == "visits,basket_size",
              "the scaler is the step before the model");
        Check(p.model_steps_adjacent && p.model_raw_id == 60, "the training rows reach the scaler");
        Check(p.test_id == 65 && p.test_raw_id == 63 && p.test_raw_pin == 0 && p.model_raw_pin == 0,
              "the test rows reach the scaler's copy");
        // A step between the copy and the predictor (Select Columns): the
        // predictor's rows are already scaled, so their real units are unknown.
        {
            auto g2 = g;
            auto l2 = l;
            MLNode select = Node(68, NodeType::SelectColumns, "Select Columns", 1, 1);
            g2.push_back(select);
            l2[4] = Link(74, apply, 0, select, 0);
            l2.push_back(Link(78, select, 0, predictor, 0));
            p = PlanNodeResult(66, g2, l2, none_loaded);
            Check(p.test_id == 65 && p.test_raw_id == -1, "a step between the copy and the predictor: no raw test rows");
            // A copy without the scaler's State: not the model's step.
            l2 = l;
            l2.erase(l2.begin() + 3);
            p = PlanNodeResult(66, g, l2, none_loaded);
            Check(p.test_id == 65 && p.test_raw_id == -1, "a copy that reads no State from the scaler: no raw test rows");
        }
        // One split that runs outside training (Time Series Split): Train (its
        // first output) to the scaler, Test (its third) to the copy. The raw
        // test rows are the split's Test rows, not its first output's (the
        // training rows).
        {
            MLNode data = Node(80, NodeType::DataInput, "Rows", 0, 1);
            data.parameters["file_path"] = "segments.csv";
            MLNode ts_split = Node(81, NodeType::TimeSeriesSplit, "Time Series Split", 1, 3);
            auto g2 = g;
            g2.push_back(data);
            g2.push_back(ts_split);
            std::vector<NodeLink> l2 = {Link(90, data, 0, ts_split, 0), Link(91, ts_split, 0, scaler, 0), Link(71, scaler, 0, svm, 0),
                                        Link(92, ts_split, 2, apply, 0), Link(73, scaler, 1, apply, 1), Link(74, apply, 0, predictor, 0),
                                        Link(75, svm, 1, predictor, 1), Link(76, svm, 1, model_plot, 0)};
            p = PlanNodeResult(66, g2, l2, none_loaded);
            Check(p.test_id == 65 && p.model_raw_id == 81 && p.model_raw_pin == 0, "the training rows: the split's first output");
            Check(p.test_raw_id == 81 && p.test_raw_pin == 2, "the test rows: the split's Test output, not its Train output");
        }
        // Another step between the scaler and the model: not adjacent.
        MLNode between = Node(67, NodeType::FilterRows, "Filter Rows", 1, 1);
        g.push_back(between);
        l[1] = Link(71, scaler, 0, between, 0);
        l.push_back(Link(77, between, 0, svm, 0));
        p = PlanNodeResult(66, g, l, none_loaded);
        Check(p.model_steps.size() == 1 && !p.model_steps_adjacent && p.model_raw_id == -1,
              "a step between the scaler and the model: not adjacent");
    }

    // A network (decision boundary slice S2, D1): a Plot on the output layer
    // (linked into the loss) or on the Output node draws the trained model; a
    // middle layer is refused and names the output layer.
    {
        MLNode data = Node(100, NodeType::DataInput, "Moons", 0, 1);
        data.parameters["dataset_name"] = "moons";
        MLNode loader = Node(101, NodeType::DataLoader, "Data Loader", 1, 2);
        MLNode hidden = Node(102, NodeType::Dense, "Dense 16", 1, 1);
        MLNode relu = Node(103, NodeType::ReLU, "ReLU", 1, 1);
        MLNode last = Node(104, NodeType::Dense, "Dense 2", 1, 1);
        MLNode loss = Node(105, NodeType::CrossEntropyLoss, "Cross Entropy", 2, 1);
        MLNode plot_node = Node(106, NodeType::Plot, "Network boundary", 1, 0);
        std::vector<MLNode> g = {data, loader, hidden, relu, last, loss, plot_node};
        std::vector<NodeLink> l = {Link(201, data, 0, loader, 0),   Link(202, loader, 0, hidden, 0),
                                   Link(203, hidden, 0, relu, 0),   Link(204, relu, 0, last, 0),
                                   Link(205, last, 0, loss, 0),     Link(206, loader, 1, loss, 1),
                                   Link(207, last, 0, plot_node, 0)};
        p = PlanNodeResult(106, g, l, none_loaded);
        Check(p.state == NodeResultPlan::State::TrainedModel && p.feeder_id == 104 && !p.image_data,
              "the output layer (linked into the loss): the trained model");
        Check(p.trained_prepared_by.empty(), "the Data Input's columns as they are: no step before training");
        {
            // The graph's own output layer (the Model window, slice S3): the
            // layer the loss reads, without a Plot.
            const NetworkOutput out = PlanNetworkOutput(g, l);
            Check(out.layer_id == 104 && out.layer_name == "Dense 2" && out.prepared_by.empty() && !out.image_data,
                  "the network's output layer is the loss's first input");
        }
        {
            // Put it on the canvas (slice S3, D-a and D-b).
            using Action = CanvasBoundaryPlot::Action;
            CanvasBoundaryPlot d = DecideCanvasBoundaryPlot(g, l, "trained", "trained", {});
            Check(d.action == Action::Reuse && d.plot_id == 106 && d.layer_id == 104 &&
                      d.message == "The Plot node \"Network boundary\" already reads \"Dense 2\": it is selected on the canvas.",
                  "a Plot already on the output layer is reused: " + d.message);
            auto no_plot = l;
            no_plot.pop_back();  // the Plot's link
            d = DecideCanvasBoundaryPlot(g, no_plot, "trained", "trained", {});
            Check(d.action == Action::Add && d.layer_id == 104 && d.layer_name == "Dense 2" && d.plot_id == -1,
                  "no Plot on the output layer: one is added reading it");
            auto other_reader = no_plot;
            other_reader.push_back(Link(210, relu, 0, plot_node, 0));  // a Plot on a middle layer is another plot
            Check(DecideCanvasBoundaryPlot(g, other_reader, "trained", "trained", {}).action == Action::Add,
                  "a Plot on another layer is not reused");
            d = DecideCanvasBoundaryPlot(g, no_plot, "trained", "edited", {});
            Check(d.action == Action::Refuse &&
                      d.message == "The graph on the canvas changed after this model was trained: train it again, then "
                                   "put the plot on the canvas.",
                  "the canvas changed after training: refused (D-a)");
            Check(DecideCanvasBoundaryPlot(g, no_plot, "", "", {}).action == Action::Refuse,
                  "a model without a fingerprint is refused");
            auto no_output = no_plot;
            no_output.erase(no_output.begin() + 4);  // the loss's link: no network output
            d = DecideCanvasBoundaryPlot(g, no_output, "trained", "trained", {});
            Check(d.action == Action::Refuse && d.layer_id == -1 && !d.message.empty(), "no network output: refused");
            // A second click before the canvas drew the first Plot: not added twice.
            d = DecideCanvasBoundaryPlot(g, no_plot, "trained", "trained", {104});
            Check(d.action == Action::Pending && d.plot_id == -1 &&
                      d.message == "A Plot node reading \"Dense 2\" is being added: it is selected on the canvas in a moment.",
                  "a Plot waiting to be added after the output layer is not added again: " + d.message);
            Check(DecideCanvasBoundaryPlot(g, no_plot, "trained", "trained", {103}).action == Action::Add,
                  "a Plot waiting after another step does not count");
            // A Plot on an Output node (a relay of the output layer) draws the same boundary.
            auto relayed_g = g;
            MLNode relay = Node(108, NodeType::Output, "Output", 1, 1);
            relayed_g.push_back(relay);
            auto relayed_l = no_plot;
            relayed_l.push_back(Link(211, last, 0, relay, 0));
            relayed_l.push_back(Link(212, relay, 0, plot_node, 0));
            d = DecideCanvasBoundaryPlot(relayed_g, relayed_l, "trained", "trained", {});
            Check(d.action == Action::Reuse && d.plot_id == 106 && d.layer_id == 104,
                  "a Plot on the Output relay is reused: " + d.message);
        }
        {
            // A scaler between the Data Input and the Data Loader: the rows
            // are its output, in its units.
            auto scaled_g = g;
            auto scaled_l = l;
            MLNode scaler = Node(110, NodeType::StandardScaler, "Standard Scaler", 1, 2);
            scaled_g.push_back(scaler);
            scaled_l[0] = Link(201, data, 0, scaler, 0);
            scaled_l.push_back(Link(209, scaler, 0, loader, 0));
            const auto scaled = PlanNodeResult(106, scaled_g, scaled_l, none_loaded);
            Check(scaled.state == NodeResultPlan::State::TrainedModel &&
                      scaled.trained_prepared_by == std::vector<std::string>({"Standard Scaler"}),
                  "the scaler before training is named");
            Check(PlanNetworkOutput(scaled_g, scaled_l).prepared_by == std::vector<std::string>({"Standard Scaler"}),
                  "the output layer's steps before training name the scaler");
        }

        l.back() = Link(207, hidden, 0, plot_node, 0);
        p = PlanNodeResult(106, g, l, none_loaded);
        Check(p.state == NodeResultPlan::State::Unavailable &&
                  p.reason == "Dense 16 is a middle layer: a decision boundary is drawn for the network's output, "
                              "Dense 2. To see how Dense 16 places the rows, link it into a Projector.",
              "a middle layer is refused: " + p.reason);
        Check(p.alternative_id == 104 && p.alternative_name == "Dense 2" && p.alternative_is_output,
              "it offers the output layer");

        // The Output node, and a layer linked into it, draw the model too.
        MLNode output = Node(107, NodeType::Output, "Output", 1, 0);
        g.push_back(output);
        l.push_back(Link(208, last, 0, output, 0));
        l[6] = Link(207, last, 0, plot_node, 0);
        l.erase(l.begin() + 4);  // no loss on the output layer: the Output relay names it
        p = PlanNodeResult(106, g, l, none_loaded);
        Check(p.state == NodeResultPlan::State::TrainedModel && p.feeder_id == 104, "a layer linked into Output");
        {
            // No loss: the layer linked into the Output node is the output.
            const NetworkOutput relay = PlanNetworkOutput(g, l);
            Check(relay.layer_id == 104 && relay.layer_name == "Dense 2", "the Output relay names the output layer");
            Check(PlanNetworkOutput(g, l, 107).layer_id == 104, "a Plot on the Output node draws the layer linked into it");
            // Neither a loss nor an Output node: no network output.
            auto bare = l;
            bare.pop_back();  // the link into Output
            Check(PlanNetworkOutput(g, bare).layer_id == -1, "no loss and no Output node: no output layer");
        }

        // A Dashboard reads tables only: never the trained model.
        g[6].type = NodeType::Dashboard;
        p = PlanNodeResult(106, g, l, none_loaded);
        Check(p.state != NodeResultPlan::State::TrainedModel, "a Dashboard on the output layer is not the model");
        g[6].type = NodeType::Plot;

        // Images above the network: the plan says so (the lane refuses).
        g[0].parameters["folder_path"] = "examples/datasets/cats_dogs_sample";
        g[0].parameters["file_category"] = "image";
        p = PlanNodeResult(106, g, l, none_loaded);
        Check(p.state == NodeResultPlan::State::TrainedModel && p.image_data, "an image network is marked");
    }

    // Nothing wired in.
    p = PlanNodeResult(9, nodes, {}, none_loaded);
    Check(p.state == NodeResultPlan::State::NotConnected && p.feeder_id == -1, "not connected");
    std::cout << "node result plan: closure only, links and pins, staleness, loaded, unavailable, not connected. OK\n";
    return 0;
}
