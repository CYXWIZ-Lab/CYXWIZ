#pragma once

// Train > Resume a run... (TOFIX242 2.6h): the graph's runs that kept a
// resume checkpoint (resume_run_presentation.h) in one table, and Resume.
// An RL graph's runs are listed in the same window (TOFIX262 RL-3): their
// rows are built by core/rl_keeping_presentation.

#include "../../core/graph_model.h"
#include "../../core/resume_run_presentation.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

// The folder a graph's runs write to, as Train resolves it: its Data
// Loader's checkpoint_dir (relative: the project's, or with no project the
// no-project folder's), else the project's checkpoints folder, else the
// no-project checkpoints folder.
std::filesystem::path GraphRunsFolder(const std::vector<gui::MLNode>& nodes, const std::string& project_root,
                                      const std::string& project_checkpoints);

class ResumeRunDialog {
public:
    // `on_resume` gets the chosen row's path: a resume checkpoint, or an RL run's folder.
    void SetOnResume(std::function<void(const std::filesystem::path&)> on_resume) { on_resume_ = std::move(on_resume); }
    // Why no run may start now (empty when one may): Resume waits for it.
    void SetBusyReason(std::function<std::string()> busy_reason) { busy_reason_ = std::move(busy_reason); }
    // `on_open_graph` gets the graph file of the chosen row's run (a row that
    // names one has the link "Open the run's graph"); the window closes first.
    void SetOnOpenGraph(std::function<void(const std::filesystem::path&)> on_open_graph) {
        on_open_graph_ = std::move(on_open_graph);
    }
    // Lists the runs of `folder` against the graph on the canvas now.
    void Open(const std::filesystem::path& folder, const ResumeRunRequest& now);
    // The same window over rows built elsewhere: an RL graph's runs.
    void Open(ResumeRunList list);
    void Render();

private:
    std::function<void(const std::filesystem::path&)> on_resume_;
    std::function<void(const std::filesystem::path&)> on_open_graph_;
    std::function<std::string()> busy_reason_;
    ResumeRunList list_;
    size_t selected_ = 0;  // list_ stays in order until the next Open
    bool open_request_ = false;
    bool details_open_ = false;
};

}  // namespace cyxwiz
