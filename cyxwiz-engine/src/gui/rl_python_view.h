#pragma once

// Draws the Python SDK tab of the RL Training Dashboard (TOFIX273 4n). The
// scripts and words are core/rl_python_presentation's. Main thread only.

#include "../core/rl_python_presentation.h"

namespace gui {

void RenderPython(const cyxwiz::rl_python::Page& page);

}  // namespace gui
