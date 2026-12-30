// logs_panel.h - what the node writes into its log
#pragma once

#include "gui/log_lines.h"
#include "ipc/node_watch.h"

#include <chrono>
#include <string>

namespace cyxwiz::servernode::gui {

class LogsPanel {
public:
    explicit LogsPanel(ipc::NodeWatch& node) : node_(node) {}
    void Render();

private:
    void AskForLines();

    ipc::NodeWatch& node_;
    LogLines lines_;
    int meeting_ = 0;  // the node whose they are
    bool asked_ = false;
    std::chrono::steady_clock::time_point next_{};
    std::string problem_;

    int level_ = 0;
    char search_[256] = "";
    bool at_end_ = true;  // the newest line stays in sight
};

}  // namespace cyxwiz::servernode::gui
