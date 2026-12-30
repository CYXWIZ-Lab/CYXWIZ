// one_window.h - a node has one window: opened again, the open one comes to the
// front. The node finds it the same way. Windows only.
#pragma once

#include <string>

namespace cyxwiz::servernode::core {

// Brings the window of the node at this address to the front. False: none is open.
bool ShowNodeWindow(const std::string& node);
void CloseNodeWindow(const std::string& node);  // as its X does

// This program's right to be that window, until it ends
class NodeWindowPlace {
public:
    // Waits while another one opens or closes now
    explicit NodeWindowPlace(const std::string& node);
    ~NodeWindowPlace();
    NodeWindowPlace(const NodeWindowPlace&) = delete;
    NodeWindowPlace& operator=(const NodeWindowPlace&) = delete;
    bool Taken() const { return taken_; }  // another one is, and it is in front now
    void Has(void* window) const;          // HWND

private:
    std::string node_;
    void* turn_ = nullptr;
    bool taken_ = false;
};

}  // namespace cyxwiz::servernode::core
