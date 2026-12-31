// node_icon.h - the node's mark at the clock of Windows' taskbar, among the hidden
// icons, for as long as the node runs. Its window can be closed: this stays. Windows
// only; other systems have the window and `cyxwiz-node status`.
#pragma once

#include "core/node_status.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace cyxwiz::servernode::core {

struct IconNow {
    std::string hint;             // "CyxWiz Node: Online and free"
    std::string state;            // the first line of its menu
    std::optional<bool> offline;  // what its owner can choose now, see OfflineChoice
    bool quiet = false;           // grey: others cannot use this machine now
    bool operator==(const IconNow&) const = default;
};
IconNow IconOf(const NodeStatus& node);

class NodeIcon {
public:
    // What its owner chose. Each may take its time: the icon goes on answering
    struct Choices {
        std::function<void()> open_window;  // null: this node came without its window
        std::function<void(bool offline)> go_offline;
        std::function<std::string(const NodeStatus&)> before_exit;  // the question; at once
        std::function<void()> exit;
    };
    explicit NodeIcon(Choices choices);
    ~NodeIcon();  // takes it away
    NodeIcon(const NodeIcon&) = delete;
    NodeIcon& operator=(const NodeIcon&) = delete;

    void Show(const NodeStatus& node);
    void NodeStops();    // from now on it offers nothing
    bool Shown() const;  // false: there is no taskbar here

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace cyxwiz::servernode::core
