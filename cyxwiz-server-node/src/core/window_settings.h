// window_settings.h - what the node's window remembers of its own, in the node's
// folder of the user's profile. What the node does is in the node's settings.
#pragma once

#include <filesystem>

namespace cyxwiz::servernode::core {

struct WindowSettings {
    bool light = false;
    bool knows_node_goes_on = false;  // it was said that closing the window does not end the node
    bool operator==(const WindowSettings&) const = default;
};

std::filesystem::path WindowSettingsFile();
// What the file does not say, or says wrong, is as in a new window
WindowSettings ReadWindowSettings(const std::filesystem::path& file);
bool WriteWindowSettings(const std::filesystem::path& file, const WindowSettings& settings);

}  // namespace cyxwiz::servernode::core
