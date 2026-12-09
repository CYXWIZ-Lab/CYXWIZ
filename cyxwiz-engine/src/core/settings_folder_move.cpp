#include "settings_folder_move.h"

#include <fstream>
#include <system_error>

namespace cyxwiz::core {

namespace fs = std::filesystem;

fs::path SignInFile(const UserFolders& folders) {
    return UserFile(folders.config, fs::path("Engine") / "session.json");
}

fs::path RecentProjectsFile(const UserFolders& folders) {
    return UserFile(folders.config, "recent_projects.json");
}

bool PrepareOwnerOnlyFolder(const fs::path& folder, std::string& error) {
    std::error_code ec;
    fs::create_directories(folder, ec);
    if (ec) {
        error = "cannot create " + folder.string() + " (" + ec.message() + ")";
        return false;
    }
#ifndef _WIN32
    fs::permissions(folder, fs::perms::owner_all, fs::perm_options::replace, ec);
    if (ec) {
        error = "cannot make " + folder.string() + " owner-only (" + ec.message() + ")";
        return false;
    }
#endif
    return true;
}

bool PrepareOwnerOnlyFile(const fs::path& file, std::string& error) {
    if (!PrepareOwnerOnlyFolder(file.parent_path(), error)) return false;
    std::error_code ec;
    if (!fs::exists(fs::symlink_status(file, ec))) {
        std::ofstream create(file, std::ios::app);
        if (!create) {
            error = "cannot create " + file.string();
            return false;
        }
    }
#ifndef _WIN32
    ec.clear();
    fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, ec);
    if (ec) {
        error = "cannot make " + file.string() + " owner-only (" + ec.message() + ")";
        return false;
    }
#endif
    return true;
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
    if (const auto to = SignInFile(folders); !to.empty()) files.push_back({"sign-in", old_sign_in, to, true});
    if (const auto to = RecentProjectsFile(folders); !to.empty())
        files.push_back({"recent projects", xdg_config / "recent_projects.json", to, false});
    return files;
}

namespace {

// Renames, or across file systems copies to a temporary name beside `to` and
// renames that into place; a failed copy leaves nothing at `to`.
bool MoveFile(const fs::path& from, const fs::path& to, std::error_code& ec) {
    ec.clear();
    fs::rename(from, to, ec);
    if (!ec) return true;
    fs::path partial = to;
    partial += ".moving";
    ec.clear();
    fs::remove(partial, ec);
    ec.clear();
    if (!fs::copy_file(from, partial, ec) || ec) {
        std::error_code ignored;
        fs::remove(partial, ignored);
        if (!ec) ec = std::make_error_code(std::errc::io_error);
        return false;
    }
    fs::rename(partial, to, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(partial, ignored);
        return false;
    }
    fs::remove(from, ec);  // the copy is in place: a left older file is only said
    if (ec) ec.clear();
    return true;
}

void RemoveEmptiedFolders(const fs::path& from) {
    std::error_code ec;
    for (auto dir = from.parent_path();
         dir.has_relative_path() && dir.filename() != ".config" && dir.filename() != "Application Support";
         dir = dir.parent_path()) {
        if (!fs::is_directory(dir, ec) || !fs::is_empty(dir, ec)) break;
        fs::remove(dir, ec);
    }
}

}  // namespace

std::vector<std::string> MoveLegacySettingsFiles(const std::vector<LegacySettingsFile>& files) {
    std::vector<std::string> lines;
    for (const auto& file : files) {
        std::error_code ec;
        const auto status = fs::symlink_status(file.from, ec);
        if (ec || !fs::exists(status)) continue;
        if (fs::is_symlink(status)) {
            lines.push_back("Settings folder: " + file.from.string() + " is a link; the " + file.what +
                            " is not moved through it and stays where it points");
            continue;
        }
        if (!fs::is_regular_file(status)) continue;
        if (fs::exists(fs::symlink_status(file.to, ec)) && !ec) {
            if (file.credential) {
                fs::remove(file.from, ec);
                lines.push_back("Settings folder: kept the " + file.what + " in " + file.to.string() +
                                (ec ? "; the older copy " + file.from.string() + " could not be removed (" +
                                          ec.message() + ")"
                                    : "; removed the older copy " + file.from.string()));
                if (!ec) RemoveEmptiedFolders(file.from);
            } else {
                lines.push_back("Settings folder: kept the " + file.what + " in " + file.to.string() +
                                "; the older " + file.from.string() + " is left in place");
            }
            continue;
        }
        ec.clear();
        std::string private_error;
        if (file.credential) {
            if (!PrepareOwnerOnlyFolder(file.to.parent_path(), private_error)) {
                lines.push_back("Settings folder: the " + file.what + " is not moved: " + private_error);
                continue;
            }
        } else {
            fs::create_directories(file.to.parent_path(), ec);
        }
        const bool moved = MoveFile(file.from, file.to, ec);
        if (!moved || !fs::is_regular_file(file.to, ec)) {
            lines.push_back("Settings folder: the " + file.what + " could not be moved from " + file.from.string() +
                            " to " + file.to.string() + (ec ? " (" + ec.message() + ")" : std::string()));
            continue;
        }
        if (file.credential && !PrepareOwnerOnlyFile(file.to, private_error))
            lines.push_back("Settings folder: the " + file.what + " in " + file.to.string() +
                            " may be readable by others: " + private_error);
        lines.push_back("Settings folder: moved the " + file.what + " from " + file.from.string() + " to " +
                        file.to.string());
        RemoveEmptiedFolders(file.from);
    }
    return lines;
}

}  // namespace cyxwiz::core
