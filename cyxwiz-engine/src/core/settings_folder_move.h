#pragma once

// One settings folder on Linux and macOS: ~/.cyxwiz (core/user_folders.h,
// UserConfigDir). Older Engines kept the sign-in and the recent projects
// list elsewhere; the Engine moves them once, at start, and logs each move.
// Windows is unchanged (everything already in %APPDATA%\CyxWiz). GUI-free.

#include "user_folders.h"

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz::core {

// The sign-in (session.json) in the settings folder: <settings>/Engine/session.json
// on every platform; empty when no settings folder is known.
std::filesystem::path SignInFile(const UserFolders& folders);
// The recent projects list in the settings folder; empty when none is known.
std::filesystem::path RecentProjectsFile(const UserFolders& folders);

struct LegacySettingsFile {
    std::string what;  // "sign-in", "recent projects"
    std::filesystem::path from;
    std::filesystem::path to;
};

// What an older Engine kept outside the settings folder on this platform:
// Linux ~/.config/cyxwiz/engine/session.json, macOS
// ~/Library/Application Support/CyxWiz/Engine/session.json, and on both
// ~/.config/cyxwiz/recent_projects.json. None on Windows.
std::vector<LegacySettingsFile> LegacySettingsFiles(UserFolderPlatform platform, const UserFolderEnvironment& env);

// Moves each file that exists to its place when nothing is there yet (a file
// already in the settings folder wins: the older one is left and said so),
// then removes the older folders left empty. One line per file, to log.
std::vector<std::string> MoveLegacySettingsFiles(const std::vector<LegacySettingsFile>& files);

}  // namespace cyxwiz::core
