#pragma once

// Headless training of a saved graph with the shared core (TOFIX118 P2): the
// path a Server Node runs for a training job, equivalent to the Engine's
// Train for graphs whose Data Inputs feed the loader directly.
//
// Supported: Data Input files in Parquet or Arrow IPC; sequence (token
// window / causal-LM) graphs with supplied train/validation/test roles, and
// tabular graphs. Refused with a reason (fail closed, never skipped): graphs
// with preprocessing or data-transform nodes on the data path, other input
// kinds (image/audio/text folders, CSV), or a graph that does not compile.

#include "cloud_dataset_file_format.h"
#include "graph_document.h"
#include "graph_training_job_timing.h"
#include "job_admission.h"
#include "training_failure.h"
#include "training_executor.h"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class ArrowDataset;
class ParquetBackedDataset;

struct GraphTrainingJobRequest {
    std::string graph_json;
    // Optional: Data Input dataset_name -> local file, replacing the node's
    // file_path (a node maps the job's datasets onto its own storage).
    std::map<std::string, std::string> dataset_files;
    int epochs_override = 0;       // 0 = the graph's Data Loader
    int batch_size_override = 0;   // 0 = the graph's Data Loader
    std::string checkpoint_dir_override;
    // Resume checkpoints (TOFIX118 P4e): when set, this folder is the run's
    // folder: its best and a resume checkpoint at every epoch end;
    // resume_from continues a run from a checkpoint folder, or from the
    // newest one under resume_checkpoint_root when it is "latest".
    std::filesystem::path resume_checkpoint_root;
    std::string resume_from;
    // > 0: language-model epochs are also checkpointed every that many
    // optimizer steps (P4e-2); 0: epoch ends only.
    int resume_checkpoint_every_steps = 0;
};

struct GraphTrainingJobCallbacks {
    // Once the graph is compiled against its data, before its model takes any memory: whether
    // it may train here.
    std::function<AdmissionDecision(const TrainingConfiguration&)> admit;
    // Once the graph is compiled and prepared, before the first batch.
    std::function<void(int epochs, int batch_size)> on_start;
    BatchCallback on_batch;
    EpochCallback on_epoch;
    // Polled between batches; true stops the run (reported as cancelled).
    std::function<bool()> should_cancel;
    // Polled likewise; true stops the run after writing a resume checkpoint
    // at the batch it stops on, any kind of data (reported as cancelled;
    // TOFIX118 gap 6, TOFIX242 2.6e).
    std::function<bool()> should_stop_with_checkpoint;
    // Polled likewise; true holds training between batches until it turns
    // false again (TOFIX118 P4d).
    std::function<bool()> should_pause;
    // A resume checkpoint was written (TOFIX118 P4e-3): its folder, epoch and
    // the batches of that epoch it covers (0 at an epoch end).
    std::function<void(const std::filesystem::path& checkpoint, int epoch, int next_batch)> on_checkpoint;
};

struct GraphTrainingJobResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;            // why the job did not train (or failed)
    TrainingFailureKind failure = TrainingFailureKind::None;  // category of `error`
    TrainingMetrics metrics;      // final metrics when it ran
    GraphTrainingJobTiming timing;
    // Trained model (sequential or a graph with branches); on cancel, the
    // partially trained model.
    std::unique_ptr<IExecutableModel> model;
};

// The graph's Data Inputs loaded (large Parquet files stay on disk) and the
// graph compiled and prepared against them, as RunGraphTrainingJob does
// before it builds batchers. Also used to build a trained model outside
// training (LM Generation's checkpoint loading).
struct PreparedGraphJob {
    TrainingConfiguration config;
    std::map<std::string, std::shared_ptr<ArrowDataset>> datasets;
    std::map<std::string, std::shared_ptr<ParquetBackedDataset>> disk_datasets;
    std::map<std::string, std::string> source_paths;
    // A shipped file's SHA-256 as its transfer verified it (the Data Input's
    // file_sha256): its identity for a resume, in place of the file's
    // modification time (a node fetches it again for a job sent again).
    std::map<std::string, std::string> source_sha256;
};

// A failed result (with error and failure kind) when the graph is refused;
// an empty error when `prepared` is ready.
GraphTrainingJobResult PrepareGraphJob(const GraphTrainingJobRequest& request, PreparedGraphJob& prepared);

// Loads the graph's inputs, compiles, trains to completion on the calling
// thread and returns the outcome.
GraphTrainingJobResult RunGraphTrainingJob(const GraphTrainingJobRequest& request,
                                           const GraphTrainingJobCallbacks& callbacks = {});

// Remote jobs ship whole dataset files to the node (owner decision
// 2026-09-26): the Data Input datasets a graph trains from, and the supplied
// Test inputs (Data Split's Test role) that never leave the host.
// A Data Input whose file lives in CyxCloud (TOFIX164): the node streams it
// from the gateway with a token the Engine obtains; the Engine ships nothing.
// Read from the Data Input parameters cloud_dataset_id, cloud_file_id,
// cloud_file_name and cloud_size_bytes.
struct CloudJobDataset {
    std::string dataset_name;  // the graph's Data Input dataset_name
    std::string dataset_id;    // CyxCloud dataset UUID (what the access token covers)
    std::string file_id;       // the file's UUID in that dataset
    std::string file_name;     // its name in the dataset; the extension says the format
    uint64_t size_bytes = 0;   // 0 when unknown
};

struct GraphJobDatasetPlan {
    std::vector<std::string> ship;          // dataset_name of each training/validation input
    std::vector<std::string> kept_private;  // dataset_name of each supplied Test input
    std::vector<CloudJobDataset> cloud;     // training/validation inputs fetched from CyxCloud
};

// CloudDatasetFileFormatKnown (Arrow IPC or Parquet) comes from
// cloud_dataset_file_format.h, shared with the dialog and the browser.

// False with a reason for a graph RunGraphTrainingJob would refuse
// (preparation steps, subgraphs, unreadable) and for one that names a file
// besides its datasets - checked before anything is sent, and by the node.
bool PlanGraphJobDatasets(const std::string& graph_json, GraphJobDatasetPlan& plan, std::string& error);

// dataset_name -> the file each Data Input reads on this machine: its
// file_path resolved against the project root (graphs save project-relative
// paths). For GraphTrainingJobRequest::dataset_files when the Engine runs a
// job itself (the job-fit probe). Inputs without a file_path (cloud sources)
// are left out.
std::map<std::string, std::string> DataInputFiles(const std::string& graph_json, const std::string& project_root);

// The batch size and epochs the job trains with: the graph's Data Loader
// node owns them (GraphCompiler::ReadLoopSettings). The defaults for a graph
// that does not parse; the job itself reports that.
GraphLoopSettings GraphJobLoopSettings(const std::string& graph_json);

// The job's graph with each shipped Data Input reading its local file (and
// carrying the file's verified SHA-256 as file_sha256, when `sha256` has it)
// and the `drop` inputs (with their links) removed. Every remaining Data
// Input needs a file. The rest of the document is unchanged.
bool BindGraphJobDatasets(const std::string& graph_json, const std::map<std::string, std::string>& files,
                          const std::map<std::string, std::string>& sha256, const std::vector<std::string>& drop,
                          std::string& bound_json, std::string& error);

}  // namespace cyxwiz
