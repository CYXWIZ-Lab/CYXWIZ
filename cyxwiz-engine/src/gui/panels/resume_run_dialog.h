#pragma once

// Train > Resume a run... (TOFIX242 2.6h): the graph's runs that kept a
// resume checkpoint (resume_run_presentation.h) in one table, and Resume.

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
    // `on_resume` gets the chosen resume checkpoint.
    void SetOnResume(std::function<void(const std::filesystem::path&)> on_resume) { on_resume_ = std::move(on_resume); }
    // Why no run may start now (empty when one may): Resume waits for it.
    void SetBusyReason(std::function<std::string()> busy_reason) { busy_reason_ = std::move(busy_reason); }
    // Lists the runs of `folder` against the graph on the canvas now.
    void Open(const std::filesystem::path& folder, const ResumeRunRequest& now);
    void Render();

private:
    std::function<void(const std::filesystem::path&)> on_resume_;
    std::function<std::string()> busy_reason_;
    std::filesystem::path folder_;
    ResumeRunRequest now_;
    ResumeRunList list_;
    std::string selected_;  // the selected row's checkpoint folder
    bool open_request_ = false;
    bool details_open_ = false;
};

}  // namespace cyxwiz
