#pragma once

#include <cstdint>
#include <imgui.h>
#include <string>
#include <vector>
#include "studio_geometry.h"

namespace gui::studio_cards {

enum class PanelAction { None, Properties, Info, Debugger, Menu };

// Each editor owns one popup. A replacement graph may reuse the same integer IDs.
class PanelButtons {
public:
    void Begin(uint64_t generation, bool blocked);
    void Draw(int id, const std::string& name, int ordinal, ImVec2 min, ImVec2 max, float height,
              bool compact, PanelAction active);
    void Finish(studio::Rect canvas, studio::Rect minimap, const std::vector<studio::Rect>& metrics);
    bool Captured() const { return captured_; }
    int Target() const { return target_; }
    PanelAction Action() const { return action_; }

private:
    struct Anchor {
        int id = -1;
        std::string label;
        studio::Rect bounds{};
    };
    Anchor hover_, menu_;
    PanelAction hovered_ = PanelAction::None, action_ = PanelAction::None;
    int target_ = -1;
    uint64_t generation_ = 0;
    bool blocked_ = false, captured_ = false, menu_visible_ = false;
};

} // namespace gui::studio_cards
