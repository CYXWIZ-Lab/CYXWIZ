// allocation_panel.h - which devices the owner lends, and how much of each
#pragma once

#include "ipc/node_watch.h"

#include <string>
#include <vector>

namespace cyxwiz::servernode::gui {

class AllocationPanel {
public:
    explicit AllocationPanel(ipc::NodeWatch& node) : node_(node) {}
    void Render();

private:
    void Device(cyxwiz::daemon::NodeDevice& device, int index);
    bool LendsAny() const;  // by the choice on the page
    void Apply();

    ipc::NodeWatch& node_;
    std::vector<cyxwiz::daemon::NodeDevice> devices_;  // as they are, with what the owner changes here
    int meeting_ = 0;       // the node whose they are
    bool changed_ = false;
    bool applying_ = false;
    std::string said_;      // how the last Apply went
    bool went_wrong_ = false;
};

}  // namespace cyxwiz::servernode::gui
