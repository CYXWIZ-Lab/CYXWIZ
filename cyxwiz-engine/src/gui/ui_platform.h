#pragma once

// Small platform actions shared by screens (TOFIX129): open a web page,
// show a file or folder in the system file manager.

#include <string>

namespace cyxwiz::ui {

// Opens the URL in the default browser. Returns false when it could not start.
bool OpenUrl(const std::string& url);

// Opens the file with its program, and shows it in its folder when no program does.
void OpenFile(const std::string& path);

// Shows the file selected in its folder (Explorer, Finder) or opens the
// folder. Returns false when it could not start.
bool ShowInFileManager(const std::string& path);

}  // namespace cyxwiz::ui
