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

#ifdef _WIN32
#include <windows.h>
#endif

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

#ifndef _WIN32
// The permission bits others (group, world) have: none for a private file
bool OwnerOnly(const fs::path& path) {
    const auto perms = fs::status(path).permissions();
    const auto others = fs::perms::group_all | fs::perms::others_all;
    return (perms & others) == fs::perms::none;
}
#endif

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
#ifndef _WIN32
        Check(OwnerOnly(home / ".cyxwiz" / "Engine") &&
                  fs::status(home / ".cyxwiz" / "Engine").permissions() == fs::perms::owner_all,
              "the moved sign-in's folder is owner-only (0700)");
        Check(fs::status(home / ".cyxwiz" / "Engine" / "session.json").permissions() ==
                  (fs::perms::owner_read | fs::perms::owner_write),
              "the moved sign-in is owner read/write only (0600)");
#endif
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
        Write(home / ".config" / "cyxwiz" / "recent_projects.json", "old recent");
        Write(home / ".cyxwiz" / "recent_projects.json", "new recent");
        Write(home / ".cyxwiz" / "Engine" / "session.json.moving", "cut short");  // an interrupted start's copy
        const auto lines = cyxwiz::core::MoveLegacySettingsFiles(
            cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, Home(home)));
        Check(Read(home / ".cyxwiz" / "Engine" / "session.json") == "new", "the settings folder's sign-in is kept");
        Check(!fs::exists(home / ".cyxwiz" / "Engine" / "session.json.moving"),
              "a copy an interrupted start left beside it is removed");
        Check(!fs::exists(home / ".config" / "cyxwiz" / "engine"),
              "the older sign-in (a credential) is removed, with its emptied folder");
        Check(Read(home / ".cyxwiz" / "recent_projects.json") == "new recent" &&
                  Read(home / ".config" / "cyxwiz" / "recent_projects.json") == "old recent",
              "the older recent projects list is left in place");
        Check(lines.size() == 2 && lines[0].find("removed the older copy") != std::string::npos &&
                  lines[1].find("is left in place") != std::string::npos,
              "and the log says so for each");
    }

    std::printf("a private file stays private\n");
    {
        const fs::path file = scratch / "private" / ".cyxwiz" / "Engine" / "session.json";
        std::string error;
        Check(cyxwiz::core::PrepareOwnerOnlyFile(file, error) && fs::is_regular_file(file),
              "the sign-in file is made before it is written: " + error);
#ifndef _WIN32
        Check(fs::status(file.parent_path()).permissions() == fs::perms::owner_all, "its folder is 0700");
        Check(fs::status(file).permissions() == (fs::perms::owner_read | fs::perms::owner_write), "it is 0600");
        fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read |
                                  fs::perms::others_read,
                        fs::perm_options::replace);
        fs::permissions(file.parent_path(), fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                                                fs::perms::others_read | fs::perms::others_exec,
                        fs::perm_options::replace);
        Write(file, "token");
        Check(cyxwiz::core::PrepareOwnerOnlyFile(file, error) && OwnerOnly(file) && OwnerOnly(file.parent_path()) &&
                  Read(file) == "token",
              "an existing readable one (0644 in 0755) is made owner-only again, its content kept: " + error);

        // A link put where the sign-in goes is refused, and what it points at is not changed
        const fs::path target = scratch / "private" / "elsewhere.txt";
        Write(target, "other");
        fs::permissions(target, fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read |
                                    fs::perms::others_read,
                        fs::perm_options::replace);
        const fs::path link = file.parent_path() / "linked.json";
        fs::create_symlink(target, link);
        std::string link_error;
        Check(!cyxwiz::core::PrepareOwnerOnlyFile(link, link_error) && !link_error.empty(),
              "a link in the sign-in's place is refused: " + link_error);
        Check(!OwnerOnly(target) && Read(target) == "other", "the file it points at keeps its mode and content");
#endif
    }

#ifndef _WIN32
    std::printf("a link is not followed\n");
    {
        const fs::path home = scratch / "link";
        Write(home / "elsewhere" / "session.json", "linked");
        fs::create_directories(home / ".config" / "cyxwiz" / "engine");
        fs::create_symlink(home / "elsewhere" / "session.json", home / ".config" / "cyxwiz" / "engine" / "session.json");
        const auto lines = cyxwiz::core::MoveLegacySettingsFiles(
            cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, Home(home)));
        Check(!fs::exists(home / ".cyxwiz" / "Engine" / "session.json") &&
                  fs::is_symlink(home / ".config" / "cyxwiz" / "engine" / "session.json") &&
                  Read(home / "elsewhere" / "session.json") == "linked",
              "a linked older sign-in is left as it is");
        Check(lines.size() == 1 && lines[0].find("is a link") != std::string::npos, "and the log says so");
    }
#else
    std::printf("a move that cannot happen leaves nothing behind\n");
    {
        // The older file held open with no sharing: neither renamed nor copied
        const fs::path home = scratch / "locked";
        const fs::path old_file = home / ".config" / "cyxwiz" / "engine" / "session.json";
        Write(old_file, "token");
        HANDLE held = CreateFileW(old_file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                  nullptr);
        Check(held != INVALID_HANDLE_VALUE, "the older sign-in is held open");
        const auto lines = cyxwiz::core::MoveLegacySettingsFiles(
            cyxwiz::core::LegacySettingsFiles(UserFolderPlatform::Linux, Home(home)));
        if (held != INVALID_HANDLE_VALUE) CloseHandle(held);
        const fs::path engine = home / ".cyxwiz" / "Engine";
        Check(!fs::exists(engine / "session.json") && !fs::exists(engine / "session.json.moving"),
              "no sign-in, cut short or whole, and no temporary copy in the settings folder");
        Check(Read(old_file) == "token", "the older sign-in is untouched");
        Check(lines.size() == 1 && lines[0].find("could not be moved") != std::string::npos, "and the log says so");
    }
#endif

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
