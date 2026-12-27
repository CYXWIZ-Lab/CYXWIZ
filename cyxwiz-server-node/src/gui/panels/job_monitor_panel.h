// job_monitor_panel.h - every job the node has and had
#pragma once

#include "ipc/node_watch.h"

#include <string>

namespace cyxwiz::servernode::gui {

class JobMonitorPanel {
public:
    explicit JobMonitorPanel(ipc::NodeWatch& node) : node_(node) {}
    void Render();

private:
    void StopDialog();

    ipc::NodeWatch& node_;
    int shown_ = 0;  // of those that ended: all, finished, the others
    std::string stop_id_, stop_name_;
    std::string problem_;  // why a job was not stopped
};

}  // namespace cyxwiz::servernode::gui
