#pragma once

// Train > Resume a run (TOFIX242 2.6h): the runs of a graph that kept a
// resume checkpoint, what each continues at, whether it is exact, and
// whether this graph can continue it (CheckResumePlan with what the graph
// says before its data loads). Also the restored epochs a resumed run draws
// on the Training Dashboard. Pure: files and data, no ImGui.

#include "graph_model.h"
#include "loader_settings.h"
#include "training_checkpoint.h"

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// What the graph on the canvas would train now.
struct ResumeRunRequest {
    std::string graph_fingerprint;  // TrainingGraphFingerprint
    int epochs = 0;
    int batch_size = 0;
    int grad_accum_steps = 1;
    LoaderSettings loader;  // its Stop after and the validation's batch size are compared
    // Every built-in loss's weight by its node (TOFIX251 251.15), so a resume
    // of a run with several losses names a changed weight.
    std::map<int, float> loss_weights;
    std::string invalid_setting;  // malformed Data Loader values block resume
};
// From the graph's Data Loader (its defaults when it has none).
ResumeRunRequest ResumeRequestFromGraph(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

struct ResumeRunRow {
    std::string run;                // the run's folder name (train-...)
    std::string checkpoint;         // resume-0004-0000000
    std::filesystem::path path;     // the checkpoint folder
    int completed_epoch = 0;        // epochs the run finished
    int next_batch = 0;             // > 0: batches of epoch completed_epoch + 1 already trained
    std::string continues_at;       // "start of epoch 4", "epoch 3, after batch 412"
    std::string saved;              // "2026-12-09 12:31" (UTC, as the checkpoint records it)
    bool can_resume = false;
    // It cannot go on now, and a setting of the graph is all that is in the
    // way ("Raise Total steps"), or it trains now: the caution tone, not the error's
    bool caution = false;
    std::filesystem::path graph_file;  // the graph the run was trained with, to open; empty: the checkpoint holds none
    std::string refusal;            // why this graph cannot continue it (sentence case, no full stop)
    std::string note;               // what it continues with ("this run trains 6 epochs; ...")
    bool exact = false;             // as far as the checkpoint records
    std::string status;             // "Exact", "Not exact", "Can't resume"
    std::string status_tooltip;
    std::string line;               // the line under the table for the selected row
    std::vector<std::pair<std::string, std::string>> details;  // Details: label / value, empty values skipped
};

struct ResumeRunList {
    std::filesystem::path folder;
    std::string heading;     // "Resume checkpoints the runs of this graph kept, in <folder>"
    std::string empty_text;  // shown when no row
    std::vector<ResumeRunRow> rows;  // newest first
};

// The resume checkpoints the run folders under `folder` (a graph's
// checkpoint folder) keep: one row each, newest first (a run that keeps more
// than one, Keep resume checkpoints above 1, has a row for each).
ResumeRunList BuildResumeRunList(const std::filesystem::path& folder, const ResumeRunRequest& now);

// The link under the chosen row, when the graph on the canvas is what stands
// in the way and the run kept its own graph (ResumeRunRow::graph_file)
inline constexpr const char* kOpenRunGraph = "Open the run's graph";
inline constexpr const char* kOpenRunGraphHelp =
    "Opens the graph this run was trained with on the canvas, as a copy: Save asks for a name. A graph with unsaved "
    "changes asks first. Then Resume a run... can go on with this run.";

// Why Resume (the button, or a double-click on a row) cannot continue
// `chosen` now; empty when it can. `busy`: why no run may start now (a
// training or a PPO run is running), empty when none is.
std::string ResumeRunBlockedReason(const ResumeRunList& list, const ResumeRunRow* chosen, const std::string& busy);

// One epoch a resumed run had trained before it stopped, as the Dashboard
// draws it (-1: not measured that epoch).
struct ResumedEpoch {
    int epoch = 0;
    double train_loss = -1.0;
    std::optional<double> val_loss;  // none: the epoch did not validate (a loss in dB is below 0)
    double train_accuracy = -1.0, val_accuracy = -1.0;  // fractions
    double train_mae = -1.0, train_rmse = -1.0, val_mae = -1.0, val_rmse = -1.0;
    // A graph with several losses (TOFIX251 251.15): each loss's own, in the
    // losses' order; val_losses empty when the epoch did not validate. Both
    // empty with one loss.
    std::vector<float> train_losses, val_losses;
    // Preference Loss (DPO): the mean margin and the reward accuracy (a fraction)
    double train_margin = -1.0, val_margin = -1.0;
    double train_reward_accuracy = -1.0, val_reward_accuracy = -1.0;
    bool has_margin = false, has_val_margin = false;  // a margin may be below 0
    // The run's own measure (run_measure.h), when the epoch had a value
    std::optional<double> train_measure, val_measure;
};
// The epochs 1 .. completed_epoch of a resumed run's restored histories
// (`restored`: the histories, completed_epoch and validated_epochs, the epochs
// the validation series' values are of).
std::vector<ResumedEpoch> ResumedEpochs(const TrainingResumeRuntime& restored);

}  // namespace cyxwiz
