// window_frame.h - the OS window frame follows the screen (TOFIX139 P7).
#pragma once

#include <imgui.h>

namespace cyxwiz::servernode::gui {

// Colours the window's title bar and border (Windows 11), and its buttons for a dark
// or a light bar. Other platforms: nothing to do.
void SetWindowFrameColor(const ImVec4& color, bool light);

}  // namespace cyxwiz::servernode::gui
