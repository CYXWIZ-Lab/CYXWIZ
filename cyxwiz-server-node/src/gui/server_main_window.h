// server_main_window.h - the node's window: its pages at the left with how the node
// is doing, and the chosen one beside them. While the node is signed out the sign-in
// is all there is.
#pragma once

#include "core/window_settings.h"
#include "gui/overview_page.h"
#include "gui/panels/allocation_panel.h"
#include "gui/panels/job_monitor_panel.h"
#include "gui/panels/logs_panel.h"
#include "gui/panels/models_panel.h"
#include "gui/panels/settings_panel.h"
#include "gui/sign_in_page.h"
#include "gui/texture.h"
#include "ipc/node_watch.h"

namespace cyxwiz::servernode::gui {

class ServerMainWindow {
public:
    // `settings`: changed here when the owner changes how the window looks
    ServerMainWindow(ipc::NodeWatch& node, core::WindowSettings& settings);

    // Takes in what the node answered and asks for what the page shows; every time
    // the program wakes up, also while nobody sees the window or works in it
    void Update(bool visible, bool focused);
    void Draw();

private:
    enum class Page { Overview, Devices, Jobs, Models, Logs, Settings };
    void Navigation(const core::NodeWindow& node);
    void Contents(const core::NodeWindow& node);
    void Do(core::NodeAction action);

    ipc::NodeWatch& node_;
    core::WindowSettings& settings_;
    Texture logo_;
    Page page_ = Page::Overview, drawn_ = Page::Overview;  // to show, and in the frame before
    int meeting_ = 0;
    bool other_account_ = false;  // the owner wants to sign in with another one
    bool card_shown_ = false;     // the sign-in, in the frame before

    SignInPage sign_in_;
    OverviewPage overview_;
    AllocationPanel allocation_;
    JobMonitorPanel jobs_;
    ModelsPanel models_;
    LogsPanel logs_;
    SettingsPanel settings_page_;
};

}  // namespace cyxwiz::servernode::gui
