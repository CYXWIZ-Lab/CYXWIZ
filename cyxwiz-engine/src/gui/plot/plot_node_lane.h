#pragma once

// The Plot node's result lane (TOFIX134 P2 step 2.3b, approved boards 4-5):
// gets each Plot node the table at its position. A loaded Data Input is read
// directly (and again when it changes); otherwise only the nodes above the
// plot run, in the background through the task system (Background Tasks shows the
// progress, Cancel stops it), on Refresh. An edit above a plot marks its
// data out of date; nothing re-runs by itself. UI thread only.

#include "../../core/graph_model.h"
#include "../../core/plot/decision_boundary_source.h"
#include "../../core/plot/neural_boundary_source.h"
#include "../../core/plot/node_result_plan.h"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {
class AsyncTask;
class PipelineExecutor;
}

namespace cyxwiz::plot {

// The table a plot reads (TOFIX154): a table in memory, or about 500,000 rows
// from row groups spread over a table kept on disk, or an image folder's list
// of images (its index: file, class, size; built in the background after it
// loads, null until then); `rows` is the dataset's own count. Null when the
// dataset is not loaded.
std::shared_ptr<arrow::Table> PlotTable(const std::string& name, int64_t& rows);

// The active model as a network's boundary needs it (the Plot node's lane and
// the Model window's Decision boundary tab, TOFIX134 S3): TrainingManager's
// snapshot (model and info under one lock), the last Run Test's table, and
// Train and Test asked when the plot is drawn. `graph_fingerprint`: the graph
// it is drawn for (NodeEditor::ModelFingerprint, recipes lowered).
NetworkBoundaryInputs ActiveNetworkInputs(const NetworkOutput& output, const std::string& model_node,
                                          const std::string& graph_fingerprint, BoundaryPlace place);

class PlotNodeLane {
public:
    struct Status {
        enum class State {
            NotConnected,  // nothing wired into the plot
            Unavailable,   // a node above runs only inside training
            Idle,          // can be read; not read yet (Refresh)
            Running,       // the nodes above are running
            Ready,         // `table` is the data at the plot
            OutOfDate,     // `table` is from before an edit above
            Failed,        // the run failed (`error`)
        };
        State state = State::NotConnected;
        std::string feeder_name;
        std::string reason;            // Unavailable
        int alternative_id = -1;       // Unavailable: the blocking node's input
        std::string alternative_name;
        std::string error;             // Failed
        bool needs_run = false;        // Refresh runs nodes (not a direct read)
        int run_node_count = 0;
        float progress = 0.0f;         // Running
        std::string progress_text;
        std::shared_ptr<arrow::Table> table;
        int64_t source_rows = 0;       // the dataset's rows: more than `table`'s when it is a sample of a table on disk
        std::string dataset_name;      // the registry name of `table` (a loaded Data Input or the run's result)
        bool sparse = false;           // dataset_name is sparse features (no `table`; a Dashboard reads them)
        std::string read_at;           // "16:42:05" when the table was read (cyxwiz::ClockNow)
        uint64_t data_version = 0;     // bumps when `table` changes
        // Pictures (TOFIX137): the plot shows images, not `table` (which is
        // then the images' file list). Not loaded: Unavailable with `reason`.
        bool images = false;
        bool images_gallery = false;   // the image-folder Data Input itself; else an image step (before and after)
        int feeder_id = -1;
        int image_input_id = -1;       // the image Data Input
        std::string image_input_name;
        // A trainer's Model pin (decision boundary, TOFIX134 slice S1): the
        // fitted model and its rows (the plot runs the model); null otherwise.
        // `model`: the plot is linked to one (`feeder_name`), read or not.
        std::shared_ptr<const BoundarySource> boundary;
        bool model = false;
        // A network's output layer (decision boundary slice S2, D1 and D3):
        // the active model over the rows it was trained on. NotTrained: no
        // model yet (Unavailable; the banner offers Train). `network_changed`:
        // the graph changed after it was trained (Train again).
        // `network_tested`: the last Run Test was of this model (else the
        // banner offers Run Test).
        enum class Network { None, NotTrained, Ready };
        Network network = Network::None;
        bool network_changed = false;
        bool network_tested = false;
        bool alternative_is_output = false;  // Unavailable: the alternative is the network's output layer
    };

    // Each frame: finishes runs, re-plans twice a second (out of date,
    // unavailable, a loaded Data Input read again when it changes).
    void Poll(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
              const std::shared_ptr<const void>& owner);
    // Reads or runs now (the Plot window's Refresh, or its first open).
    void Refresh(int plot_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                 const std::shared_ptr<const void>& owner);
    void Cancel(int plot_id);
    void Forget(int plot_id);
    const Status& StatusOf(int plot_id);

    // What its runs registered (each node's copy of its data, results) stays
    // owned here after the run, and goes when the nodes leave the graph or
    // the graph is replaced (TOFIX160: a deleted Data Input's run copy stayed
    // loaded). Not a running run's names: they are taken when it ends.
    void ReleaseNodes(const std::set<int>& node_ids);
    void ReleaseAll();
    std::set<std::string> OwnedNames();

private:
    struct Entry {
        Status status;
        NodeResultPlan plan;
        std::string result_fingerprint;  // plan fingerprint the table came from
        std::string run_fingerprint;     // of the running run
        std::shared_ptr<AsyncTask> task;
        std::shared_ptr<PipelineExecutor> executor;
        std::shared_ptr<std::string> sparse_result;  // the sparse dataset's name, when its task finishes
        std::string model_table;  // the ds_plot_model_<feeder> it registered (a trainer's model as a table)
        // A network: the active model (ActiveModelInfo::serial) and the
        // test table drawn; another one draws again.
        uint64_t drawn_serial = 0;
        const void* drawn_test = nullptr;
    };
    // Unregisters `name` unless another entry than `plot_id` still shows it
    // (TOFIX160: the model table outlived its plot until project close).
    void ReleaseModelTable(const std::string& name, int plot_id);
    void Plan(int plot_id, Entry& e, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);
    void ReadLoaded(Entry& e);
    // A network's output layer: the active model and its rows.
    void PlanNetwork(Entry& e, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);
    void Finish(Entry& e);
    void Start(int plot_id, Entry& e, const std::shared_ptr<const void>& owner);
    // A sparse vectorizer: load its Data Input, then the materializer (TOFIX134 P3).
    void StartSparse(int plot_id, Entry& e, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                     const std::shared_ptr<const void>& owner);

    // Holds only the finished runs' names (no caches, so it pins no data).
    PipelineExecutor& Owned();

    std::map<int, Entry> entries_;
    std::shared_ptr<PipelineExecutor> owned_;
    double last_plan_time_ = -1.0;
};

}  // namespace cyxwiz::plot
