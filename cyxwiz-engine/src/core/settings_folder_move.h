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

// A folder only its owner can open: created, and on Linux and macOS set to
// 0700. On Windows it is only created (the user's %APPDATA% is already
// theirs). False with the reason when it fails.
bool PrepareOwnerOnlyFolder(const std::filesystem::path& folder, std::string& error);
// A private file (the sign-in) in such a folder: created empty when missing
// and, on Linux and macOS, set to owner read/write only (0600), so writing it
// after this call never leaves it readable by others.
bool PrepareOwnerOnlyFile(const std::filesystem::path& file, std::string& error);

struct LegacySettingsFile {
    std::string what;  // "sign-in", "recent projects"
    std::filesystem::path from;
    std::filesystem::path to;
    bool credential = false;  // the sign-in: kept owner-only, an older copy is not left behind
};

// What an older Engine kept outside the settings folder on this platform:
// Linux ~/.config/cyxwiz/engine/session.json, macOS
// ~/Library/Application Support/CyxWiz/Engine/session.json, and on both
// ~/.config/cyxwiz/recent_projects.json. None on Windows.
std::vector<LegacySettingsFile> LegacySettingsFiles(UserFolderPlatform platform, const UserFolderEnvironment& env);

// Moves each file that exists to its place when nothing is there yet, then
// removes the older folders left empty. One line per file, to log.
// - A file already in the settings folder wins. The older one is left and
//   said so, except a credential, whose older copy is removed.
// - Across file systems the file is copied to a temporary name beside its
//   place and renamed into place, so a failed copy never leaves a cut-short
//   file that would win next time.
// - A credential lands owner-only (PrepareOwnerOnlyFile).
// - A link is not followed: it is left in place and said so.
std::vector<std::string> MoveLegacySettingsFiles(const std::vector<LegacySettingsFile>& files);

}  // namespace cyxwiz::core
