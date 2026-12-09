#include "settings_folder_move.h"

#include <system_error>

namespace cyxwiz::core {

std::filesystem::path SignInFile(const UserFolders& folders) {
    return UserFile(folders.config, std::filesystem::path("Engine") / "session.json");
}

std::filesystem::path RecentProjectsFile(const UserFolders& folders) {
    return UserFile(folders.config, "recent_projects.json");
}

std::vector<LegacySettingsFile> LegacySettingsFiles(UserFolderPlatform platform, const UserFolderEnvironment& env) {
    std::vector<LegacySettingsFile> files;
    if (platform == UserFolderPlatform::Windows) return files;
    const auto home = user_folders_detail::Absolute(env.home);
    if (home.empty()) return files;
    const UserFolders folders = ResolveUserFolders(platform, env);
    const auto xdg_config = home / ".config" / "cyxwiz";
    const auto old_sign_in = platform == UserFolderPlatform::MacOS
                                 ? home / "Library" / "Application Support" / "CyxWiz" / "Engine" / "session.json"
                                 : xdg_config / "engine" / "session.json";
    if (const auto to = SignInFile(folders); !to.empty()) files.push_back({"sign-in", old_sign_in, to});
    if (const auto to = RecentProjectsFile(folders); !to.empty())
        files.push_back({"recent projects", xdg_config / "recent_projects.json", to});
    return files;
}

std::vector<std::string> MoveLegacySettingsFiles(const std::vector<LegacySettingsFile>& files) {
    std::vector<std::string> lines;
    for (const auto& file : files) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file.from, ec)) continue;
        if (std::filesystem::exists(file.to, ec)) {
            lines.push_back("Settings folder: kept the " + file.what + " in " + file.to.string() + "; the older " +
                            file.from.string() + " is left in place");
            continue;
        }
        std::filesystem::create_directories(file.to.parent_path(), ec);
        ec.clear();
        std::filesystem::rename(file.from, file.to, ec);
        if (ec) {  // another file system: copy, then remove the old one
            ec.clear();
            if (std::filesystem::copy_file(file.from, file.to, ec) && !ec) std::filesystem::remove(file.from, ec);
        }
        if (ec || !std::filesystem::is_regular_file(file.to)) {
            lines.push_back("Settings folder: the " + file.what + " could not be moved from " + file.from.string() +
                            " to " + file.to.string() + (ec ? " (" + ec.message() + ")" : std::string()));
            continue;
        }
        lines.push_back("Settings folder: moved the " + file.what + " from " + file.from.string() + " to " +
                        file.to.string());
        // The older folders it leaves empty go too (never the home folder)
        for (auto dir = file.from.parent_path(); dir.has_relative_path() && dir.filename() != ".config" &&
                                                dir.filename() != "Application Support";
             dir = dir.parent_path()) {
            if (!std::filesystem::is_directory(dir, ec) || !std::filesystem::is_empty(dir, ec)) break;
            std::filesystem::remove(dir, ec);
        }
    }
    return lines;
}

}  // namespace cyxwiz::core
