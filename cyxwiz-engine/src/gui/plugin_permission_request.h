#pragma once

#include <string>

namespace cyxwiz::plugin {
struct LoadedPlugin;
}

namespace gui {

// Draws the plugin permission request that PluginManager's request queue
// shows now: what the plugin wants, a tick per permission, "Allow selected"
// (off until something is ticked) and "Start without these" (also Esc).
// Call once per frame from the main window.
void RenderPluginPermissionRequest();

// The programs "Start Programs" would let it start, its own and another
// add-on's, in a sentence or two; empty for none.
std::string ProgramsToStart(const cyxwiz::plugin::LoadedPlugin& plugin);

}  // namespace gui
