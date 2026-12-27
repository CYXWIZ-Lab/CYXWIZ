// server_application.h - the program behind the node's window: the system's window,
// its scale, and when it draws
#pragma once

#include "core/window_settings.h"
#include "ipc/node_watch.h"

#include <atomic>
#include <cstdint>
#include <memory>

struct GLFWwindow;

namespace cyxwiz::servernode::gui {

class ServerMainWindow;

class ServerApplication {
public:
    // `node.wake` is this program's to set
    explicit ServerApplication(ipc::NodeWatch::Start node);
    ~ServerApplication();

    int Run();  // until the window is closed

private:
    bool Open();
    void FitTheScreen();
    void Scale();
    void Draw();

    ipc::NodeWatch::Start start_;
    std::unique_ptr<ipc::NodeWatch> node_;
    std::unique_ptr<ServerMainWindow> main_window_;
    core::WindowSettings settings_;
    GLFWwindow* window_ = nullptr;
    bool ready_ = false;     // ImGui and its two halves
    bool drawing_ = false;
    bool frame_colour_due_ = false;  // the look is another one
    double drawn_at_ = 0.0;
    std::atomic<bool> answered_{false};  // the node said something
    float scale_ = 0.0f, density_ = 0.0f;
    std::uint32_t heights_ = 0;  // of the cards in the frame before
};

}  // namespace cyxwiz::servernode::gui
