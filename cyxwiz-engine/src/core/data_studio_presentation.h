#pragma once

// Data Studio's shell (TOFIX148 plan step 3, approved mockup v8): the open
// graph's data work as seven jobs, the data rail, the "In the graph" node
// strip per job and the last-run line. Pure data in and out: the panel reads
// the graph, the run facts and the dataset catalog into Input, draws View.

#include "graph_model.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <memory>
#include <vector>

namespace cyxwiz::studio {

enum class Job { BringIn, Explore, Prepare, Validate, Ready, Publish, Results };
constexpr size_t kJobCount = 7;
const char* JobName(Job job);

// The job a node belongs to; false for nodes no job shows (layers, losses).
bool JobOf(gui::NodeType type, Job& job);
// An image step Prepare's image recipe shows (TOFIX178 1.6): Resize, the
// crops, flips, colour and OpenCV steps and the augmentations.
bool IsImageStepType(gui::NodeType type);
// A step of recordings it shows: Voice Activity, Even Out the Level, the
// features and Audio Augmentation.
bool IsSoundStepType(gui::NodeType type);

struct GraphNode {
    int id = -1;
    gui::NodeType type{};
    std::string name;
    std::string file_path;     // a Data Input's source or an export's target
    std::string folder_path;   // an image or audio Data Input's folder
    std::string labels_csv;    // an image Data Input's labels CSV ("" for class folders)
    std::string dataset_name;  // a Data Input's registry name once loaded ("documents_train")
    std::string time_column;   // a Data Input's time column (Explore > Series and Forecast take it first)
    bool recipe = false;       // a Preparation Recipe (a Subgraph)
    std::vector<int> recipe_steps;  // display order, including steps needing repair
    int recipe_output = -1;         // bound primary output, only for a usable recipe
    std::vector<int> input_from;  // the node linked to each input pin, in pin order (-1: none)
    std::string balance;       // a Data Loader's balance mode
    std::map<std::string, std::string> parameters;  // checks, validators and outputs: their settings (Validate, Publish)
    // Its latest run in this session.
    bool ran = false;
    int64_t rows = -1, columns = -1;
    double seconds = 0.0;
    std::string outcome, error, output_dataset, finished_at;
    int64_t finished_unix_ms = 0;  // orders it against a cross-validation (finished_at is for display)
    std::string written_path;  // the file an output node wrote (Publish)
    std::string fitted_state;  // the fitted values a fitting node saved or applied
    // Its other output pins' tables: (pin name, registry table), e.g. a Cox
    // Model's ("Coefficients", "ds_operator_..._pin2").
    std::vector<std::pair<std::string, std::string>> pin_tables;
    uint64_t completion_id = 0;  // Process-local, stable across cache hits. The clock is display-only.
    bool stale = false;  // Previous result only. Do not offer it as a current table.
    std::string ResultStamp() const { return completion_id ? std::to_string(completion_id) : finished_at; }
};

// The name of a node's output pin `pin` for its run's table there ("Coefficients"),
// or "output N" (counted from 1) when the pin has no name.
std::string PinTableName(const gui::MLNode& node, int pin);

struct Dataset {
    std::string name;          // registry name ("ds_sql_101")
    std::string label;         // what the graph calls it ("Tier 1 books (ZIP text)"), may be empty
    size_t rows = 0, columns = 0;
    bool tabular = true;
    bool images = false;       // an image dataset: rows are images
    // What a row is in a set that is not a table: "clips" (an audio folder),
    // "recordings with text" (paired speech); empty: a table or images.
    std::string unit{};
};

struct Input {
    std::string graph_name;    // the graph file's stem
    std::vector<GraphNode> nodes;
    std::vector<Dataset> datasets;
    // Images or recordings whose index table is still being built: "12,480 of 25,000".
    std::map<std::string, std::string> image_index_progress;
    // What Results can show besides evaluation nodes: training runs that wrote
    // generation previews, and the latest test run's rows (test_predictions).
    size_t preview_runs = 0;
    int64_t test_rows = 0;
    // Cross-validation and learning-curve runs finished this session: the
    // Results stage's words ("" for a failed or cancelled run), the footer's
    // line and the clock time it finished ("HH:MM:SS", as a node's).
    struct FinishedEvaluation {
        std::string stage;
        std::string line;
        std::string finished_at;  // "HH:MM:SS", shown
        bool failed = false;
        bool cancelled = false;
        int64_t finished_unix_ms = 0;  // compared with the node runs' (the clock text wraps at midnight)
    };
    std::vector<FinishedEvaluation> evaluations;
};

enum class Tone { Plain, Ok, Warn, Error };

struct RailItem {
    enum class Kind { DataInput, ImageIndex, NodeResult, Published, Other };  // ImageIndex: under its Data Input
    Kind kind = Kind::Other;
    std::string label;
    std::string meta;          // rows, "pass", "not loaded"
    std::string dataset;       // what selecting it shows ("" when nothing to show yet)
    std::string tip;
    int node_id = -1;
    Tone tone = Tone::Plain;
    bool training = false;     // the table training reads (see TrainingReader)
};

// What training reads (TOFIX129 D7a, owner ruling 2026-10-31): the node wired
// into the Data Split's Training Dataset pin (the Data Loader's input without
// a Split). Start Training takes that node's result (the canvas run's, the
// prepared cache's, or a run of the steps it starts itself), so everything
// Data Studio puts on the path to it feeds training, and nothing else does.
struct TrainingReader {
    int node_id = -1;          // -1: nothing feeds a Data Split or a Data Loader
    std::string name;          // the node ("tier1_paragraphs")
    std::string dataset;       // its table ("" until it runs, or loads)
    bool split = false;        // through a Data Split (false: a Data Loader alone)
    bool data_input = false;   // the node is a Data Input (its table loads; it does not run)
};

// The line Explore shows above a table: what training makes of it.
struct ReadsNote {
    enum class Kind { None, This, Other, NotRun };
    Kind kind = Kind::None;
    std::string text;          // "Training reads this table."
    std::string link;          // a link after the text ("Show it"), "" for none
};

struct RailSection {
    std::string title;
    std::vector<RailItem> items;
};

struct NodeChip {
    std::string name;          // "Data Input", "Check"
    std::string note;          // "× 4", "tier1_paragraphs"
    std::vector<int> ids;
};

struct JobView {
    Job job = Job::BringIn;
    std::string name;
    std::string state;         // the line under the tab: "4 Data Inputs", "4 of 4 pass"
    std::vector<NodeChip> chips;
    std::vector<int> node_ids; // every node of the job (Show on canvas)
};

// Bring in: one row per Data Input node (approved mockup v8).
struct SourceRow {
    int node_id = -1;
    std::string name;
    std::string file;          // the node's file_path as written ("datasets/.../tier1_books.zip"), or its folder
    std::string source_note;   // what the source is when not one file ("image folder, labels from cat_dog.csv")
    std::string size;          // rows x columns ("7 x 6" with a times sign), or "25,000 images"; "" until loaded
    std::string state;         // "loaded", "not loaded", "failed"
    std::string detail;        // the error when it failed
    std::string dataset;       // its registry name when loaded
    Tone tone = Tone::Plain;
};

// ML readiness: splits to compare. A Data Split's inputs (train, validation,
// test in pin order) or catalog datasets named <stem>_train / _validation /
// _test.
struct SplitPart {
    std::string split;         // "train", "validation", "test"
    std::string dataset;       // registry name
    std::string label;         // what the graph calls it
};

struct SplitSet {
    std::string name;          // the Data Split's name, or the stem ("documents")
    int node_id = -1;          // the Data Split (-1: from the catalog's names)
    std::vector<SplitPart> parts;
    std::string note;          // why a split is missing ("validation: Data Input not loaded")
};

struct View {
    std::string graph_label;   // "berean_v3_tier1_paragraphs · recipe tier1_paragraphs"
    std::vector<RailSection> rail;
    std::vector<SourceRow> sources;  // Bring in
    std::vector<SplitSet> split_sets;  // ML readiness
    std::string balance;       // the graph's Data Loader balance mode ("" without one)
    std::array<JobView, kJobCount> jobs;
    std::string last_run;      // "tier1_paragraphs · 15,349 rows · 4/4 checks · 3.1 s"; "" before any run
    Tone last_run_tone = Tone::Plain;
    TrainingReader training;   // what training reads
};

// Populate canvas links in pin order, resolving recipe outputs for training.
void ConnectInputs(std::vector<GraphNode>& rows, const std::vector<gui::MLNode>& nodes,
                   const std::vector<gui::NodeLink>& links);

View Build(const Input& input);

// What training makes of `dataset` (a registry name): This when it is the
// training reader's table, Other when training reads another, NotRun when
// the reader has no table yet, None when nothing feeds a Split or a Loader.
ReadsNote TrainingReads(const View& view, const std::string& dataset);

// Prepare: a recipe's steps in run order as its step list shows them.
struct StepRow {
    int id = -1;
    std::string name;          // "tier1_paragraphs"
    std::string kind;          // "SQL Query", "Check", "step node"
    std::string meta;          // "15,349 rows · 3.1 s", "pass", "failed", "not run"
    std::string tip;           // the error or a check's outcome
    Tone tone = Tone::Plain;
    bool sql = false;          // edited in place (an SQL Query step)
};
StepRow StepRowOf(const GraphNode& node);
std::vector<StepRow> StepRows(const std::vector<GraphNode>& steps);

// Prepare and Validate share the immutable rows and index of a single
// refresh. A view retaining the previous snapshot never borrows editor data.
class GraphSnapshot {
public:
    explicit GraphSnapshot(std::vector<GraphNode> nodes = {});
    const std::vector<GraphNode>& Nodes() const;
    const GraphNode* Find(int id) const;
    int RecipeOf(int id) const;

private:
    struct Storage;
    std::shared_ptr<const Storage> storage_;
};

// The split a dataset name ends in ("documents_train" -> "train", stem
// "documents"); "" when none.
std::string SplitOfName(const std::string& name, std::string* stem = nullptr);

// "15,349"
std::string Thousands(int64_t n);

}  // namespace cyxwiz::studio
