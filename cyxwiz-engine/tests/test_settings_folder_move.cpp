// One settings folder on Linux and macOS (core/settings_folder_move): the
// sign-in and the recent projects list an older Engine kept in
// ~/.config/cyxwiz (macOS: the sign-in in Application Support) move once
// into ~/.cyxwiz, with a line each; a file already there wins; Windows has
// nothing to move. Scratch home folders only.

#include "../src/core/settings_folder_move.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    if (!ok) ++failures;
}

namespace fs = std::filesystem;
using cyxwiz::UserFolderEnvironment;
using cyxwiz::UserFolderPlatform;

void Write(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

std::string Read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

UserFolderEnvironment Home(const fs::path& home) {
    UserFolderEnvironment env;
    env.home = home;
    return env;
}

}  // namespace

int main() {
    const fs::path scratch = fs::absolute(fs::temp_directory_path() / "cyxwiz_test_settings_folder_move");
    std::error_code ec;
    fs::remove_all(scratch, ec);

    std::printf("where the files live\n");
    {
        const auto folders = cyxwiz::ResolveUserFolders(UserFolderPlatform::Linux, Home(scratch / "linux"));
        Check(cyxwiz::core::SignInFile(folders) == (scratch / "linux" / ".cyxwiz" / "Engine" / "session.json").lexically_normal(),
              "Linux: the sign-in is in ~/.cyxwiz/Engine");
        Check(cyxwiz::core::RecentProjectsFile(folders) == (scratch / "linux" / ".cyxwiz" / "recent_projects.json").lexically_normal(),
              "Linux: the recent projects are in ~/.cyxwiz");
        UserFolderEnvironment windows;
        windows.appdata = scratch / "win" / "AppData" / "Roaming";
        const auto win = cyxwiz::ResolveUserFolders(UserFolderPlatform::Windows, windows);
        Check(cyxwiz::core::SignInFile(win) == (windows.appdata / "CyxWiz" / "Engine" / "session.json").lexically_normal(),
              "Windows: the sign-in stays in %APPDATA%/CyxWiz/Engine");
        Check(cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Windows, windows).empty(),
              "Windows has nothing to move");
        Check(cyxwiz::core::SignInFile(cyxwiz::UserFolders{}).empty(), "no settings folder: no sign-in file");
    }

    std::printf("Linux: a one-time move\n");
    {
        const fs::path home = scratch / "linux_move";
        Write(home / ".config" / "cyxwiz" / "engine" / "session.json", "token");
        Write(home / ".config" / "cyxwiz" / "recent_projects.json", "recent");
        const auto files = cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, Home(home));
        const auto lines = cyxwiz::core::MoveLegacySettingsFiles(files);
        Check(Read(home / ".cyxwiz" / "Engine" / "session.json") == "token", "the sign-in moved to ~/.cyxwiz/Engine");
        Check(Read(home / ".cyxwiz" / "recent_projects.json") == "recent", "the recent projects moved to ~/.cyxwiz");
        Check(!fs::exists(home / ".config" / "cyxwiz"), "the emptied ~/.config/cyxwiz is gone");
        Check(fs::is_directory(home / ".config"), "~/.config itself stays");
        Check(lines.size() == 2 && lines[0].find("moved the sign-in from") != std::string::npos &&
                  lines[1].find("moved the recent projects from") != std::string::npos,
              "one log line per file moved");
        Check(cyxwiz::core::MoveLegacySettingsFiles(files).empty(), "a second start moves and says nothing");
    }

    std::printf("macOS: the sign-in from Application Support\n");
    {
        const fs::path home = scratch / "mac";
        const fs::path state = home / "Library" / "Application Support" / "CyxWiz";
        Write(state / "Engine" / "session.json", "mac-token");
        Write(state / "compute.json", "state stays");
        const auto lines = cyxwiz::core::MoveLegacySettingsFiles(
            cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::MacOS, Home(home)));
        Check(Read(home / ".cyxwiz" / "Engine" / "session.json") == "mac-token", "the sign-in moved to ~/.cyxwiz/Engine");
        Check(!fs::exists(state / "Engine") && Read(state / "compute.json") == "state stays",
              "its emptied folder goes, the machine state beside it stays");
        Check(lines.size() == 1, "one line");
    }

    std::printf("a file already in the settings folder wins\n");
    {
        const fs::path home = scratch / "both";
        Write(home / ".config" / "cyxwiz" / "engine" / "session.json", "old");
        Write(home / ".cyxwiz" / "Engine" / "session.json", "new");
        const auto lines = cyxwiz::core::MoveLegacySettingsFiles(
            cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, Home(home)));
        Check(Read(home / ".cyxwiz" / "Engine" / "session.json") == "new", "the settings folder's sign-in is kept");
        Check(Read(home / ".config" / "cyxwiz" / "engine" / "session.json") == "old", "the older one is left in place");
        Check(lines.size() == 1 && lines[0].find("is left in place") != std::string::npos, "and the log says so");
    }

    std::printf("nothing to move\n");
    {
        const fs::path home = scratch / "fresh";
        fs::create_directories(home);
        Check(cyxwiz::core::MoveLegacySettingsFiles(
                  cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, Home(home)))
                  .empty(),
              "a new user: no line, no folder made");
        Check(!fs::exists(home / ".cyxwiz"), "and no settings folder created by the move");
        Check(cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, UserFolderEnvironment{}).empty(),
              "no home folder: nothing to move");
    }

    fs::remove_all(scratch, ec);
    if (failures == 0) std::printf("test_settings_folder_move: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
