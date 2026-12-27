// logs_panel.h - what the node writes into its log
#pragma once

#include "ipc/node_watch.h"

#include <chrono>
#include <string>
#include <vector>

namespace cyxwiz::servernode::gui {

class LogsPanel {
public:
    explicit LogsPanel(ipc::NodeWatch& node) : node_(node) {}
    void Render();

private:
    void AskForLines();

    ipc::NodeWatch& node_;
    std::vector<cyxwiz::daemon::LogEntry> lines_;
    int meeting_ = 0;  // the node whose they are
    bool asked_ = false, known_ = false;
    std::chrono::steady_clock::time_point next_{};
    std::string problem_;

    int level_ = 0;
    char search_[256] = "";
    bool at_end_ = true;  // the newest line stays in sight
};

}  // namespace cyxwiz::servernode::gui
