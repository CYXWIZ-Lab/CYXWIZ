#pragma once

// What a Plot node needs to show its data (TOFIX134 P2, the node result
// lane): the table at the node's position. Pure: decided from a frozen copy
// of the graph, no registry or executor calls (the caller says which
// datasets are loaded).

#include "../graph_model.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz::plot {

struct NodeResultPlan {
    enum class State {
        NotConnected,  // nothing wired into the plot
        Loaded,        // a loaded Data Input: read dataset_name directly
        Run,           // run pipeline_json (only the nodes above the plot)
        Unavailable,   // a node above cannot run outside training (yet)
        Images,        // pictures (TOFIX137): an image-folder Data Input, or an image step below one
        // A network's output layer or its Output node (decision boundary
        // slice S2, owner decision D1): the active model is drawn, with the
        // rows it was trained and tested on (the lane reads them).
        TrainedModel,
    };
    State state = State::NotConnected;
    int feeder_id = -1;          // the node wired into the plot
    std::string feeder_name;
    int feeder_pin = -1;         // which of its outputs (index)
    // The output is a fitted model (a trainer's Model pin, TOFIX134 P4.7):
    // the run's model file is read as rows (plot_tree_model), not a table.
    bool model = false;
    // A model (decision boundary, TOFIX134 slice S1): the trainer's target
    // column (the rows' class), the first Classic Model Predictor whose Model
    // input is this output (its test: it and the nodes above it join the run
    // when all of them can run), and whether images are read above it (an
    // image model has no decision boundary).
    std::string model_target;
    int test_id = -1;
    std::string test_name;
    std::string test_prediction;  // that predictor's prediction column ("prediction" when not set)
    bool image_data = false;
    // Steps that fit on the trainer's rows (TOFIX253 1.6): every node with a
    // State output on the rows' way up from the trainer, rows first.
    // `model_steps_adjacent`: they sit directly above the trainer, one after
    // the other, so the rows reaching the first (`model_raw_id`'s) are the
    // rows before all of them. `test_raw_id`: the node whose rows reach the
    // predictor's Transform Only copies of those steps; -1 when the predictor
    // does not read its rows through such copies (its rows' real units are
    // then unknown). The `_pin`s say which output of that node (a split's
    // Test rows are not its first output).
    struct FittedStep {
        int id = -1;
        gui::NodeType type = gui::NodeType::StandardScaler;
        std::string name;
        std::map<std::string, std::string> parameters;
    };
    std::vector<FittedStep> model_steps;
    bool model_steps_adjacent = false;
    // TrainedModel: the data steps above the network that run before
    // training and can change its columns' values (a scaler, an encoder,
    // SQL ...), by name, rows first. The rows the boundary reads come out of
    // them, so its axes are in their units. Empty when the network reads the
    // Data Input's columns as they are (a split, the Data Loader and the
    // model's own Normalize keep them).
    std::vector<std::string> trained_prepared_by;
    int model_raw_id = -1;
    int model_raw_pin = -1;
    int test_raw_id = -1;
    int test_raw_pin = -1;
    // The feeder is a Count / TF-IDF Vectorizer with sparse output (TOFIX134
    // P3, board 19): the Data Studio run cannot make it, so the lane loads the
    // Data Input above (`input_pipeline_json`, or `dataset_name` when loaded)
    // and runs `closure_ids` through the materializer, as training does.
    bool sparse = false;
    int source_input_id = -1;
    std::string input_pipeline_json;
    std::vector<int> closure_ids;
    std::string dataset_name;    // Loaded
    std::string pipeline_json;   // Run: PipelineExecutor JSON of the closure
    int run_node_count = 0;      // Run: nodes it runs
    std::string reason;          // Unavailable: why, in words
    int alternative_id = -1;     // Unavailable: the blocking node's input
    std::string alternative_name;
    // The alternative is the network's output layer (a middle layer was
    // linked): "Plot the output layer", not "Plot its input".
    bool alternative_is_output = false;
    // Images: the feeder is the image-folder Data Input itself (a gallery)
    // or an image step of its graph (before and after); `image_input_id` is
    // that Data Input. Loaded: `dataset_name` names its images (the lane
    // reads their list too, for File list); not loaded: `reason` says so.
    bool images_gallery = false;
    int image_input_id = -1;
    std::string image_input_name;
    bool images_loaded = false;
    // Changes when any node above the plot (type, name, parameters) or a
    // link between them changes: a result made before is out of date.
    std::string fingerprint;
};

// A trained network's output as its decision boundary reads it (TOFIX134
// slice S3): the layer whose output a loss reads as its predictions (the
// loss's first input), else the layer linked into the Output node; the data
// steps above it that ran before training and can change the rows' values,
// by name, rows first (a split, the Data Loader and Normalize keep them);
// whether images are read above it. `layer_id` -1: the graph has no network
// output. The Plot node's TrainedModel state and the Model window's Decision
// boundary tab both read it.
struct NetworkOutput {
    int layer_id = -1;
    std::string layer_name;
    std::vector<std::string> prepared_by;
    bool image_data = false;
};
// `from`: the node a Plot reads (the output layer or the Output node), whose
// steps above are listed; -1: the graph's own output layer.
NetworkOutput PlanNetworkOutput(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                int from = -1);

// The Model window's "Put it on the canvas as a Plot node" (TOFIX134 S3,
// D-a and D-b): refused when the canvas graph is not the one the model was
// trained on (`model_fingerprint` against `graph_fingerprint`; a Plot added
// then would draw a model that is not the graph's) or has no network
// output; a Plot already reading the output layer, or an Output node (it
// draws the same layer, as PlanNetworkOutput reads it), is reused (selected,
// not added twice); a Plot already waiting to be added after the output
// layer (`plot_pending_after`: the steps a Plot branch is queued after, not
// on the canvas yet) is Pending; else a Plot is added reading the output layer.
struct CanvasBoundaryPlot {
    enum class Action { Refuse, Reuse, Pending, Add };
    Action action = Action::Refuse;
    int layer_id = -1;
    std::string layer_name;
    int plot_id = -1;  // Reuse: the Plot reading the layer
    std::string plot_name;
    std::string message;  // Refuse, Reuse and Pending: what the user is told
};
extern const char* const kCanvasBoundaryChangedRefusal;
CanvasBoundaryPlot DecideCanvasBoundaryPlot(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                            const std::string& model_fingerprint, const std::string& graph_fingerprint,
                                            const std::vector<int>& plot_pending_after);

// `dataset_loaded(name)` says whether a dataset is in memory (Arrow). A
// Dashboard node reads tables only: it never gets the Images state.
NodeResultPlan PlanNodeResult(int plot_node_id, const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links,
                              const std::function<bool(const std::string&)>& dataset_loaded);

}  // namespace cyxwiz::plot
