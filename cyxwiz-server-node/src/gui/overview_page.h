// overview_page.h - the first page of the node's window: how the node is doing,
// what runs, what is lent, this machine now, the last jobs. What it says is made in
// core/node_window_presentation.
#pragma once

#include "core/node_window_presentation.h"

#include <optional>

namespace cyxwiz::servernode::gui {

class OverviewPage {
public:
    enum class Go { None, Devices, Jobs };
    struct Asked {
        std::optional<core::NodeAction> action;
        Go go = Go::None;
    };
    // `goes_on`: also says once that the node works on without this window; `*goes_on`
    // is then false when the owner has read it
    Asked Render(const core::NodeWindow& node, bool* goes_on);

private:
    void Head(const core::NodeWindow& node, Asked& asked);
    void Check(const core::CheckNow& check);
    void Lent(const core::NodeWindow& node, float width, float height, Asked& asked);
    void Machine(const core::NodeWindow& node, float width, float height);
    void Ended(const core::NodeWindow& node, Asked& asked);

    // What the two cards side by side needed in the frame before: both are as high as the higher one
    float lent_height_ = 0.0f, machine_height_ = 0.0f;
};

}  // namespace cyxwiz::servernode::gui
