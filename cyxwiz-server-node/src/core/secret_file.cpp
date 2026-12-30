#include "core/secret_file.h"

#include "core/path_text.h"

#include <fstream>
#include <iterator>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cyxwiz::servernode::core {

SecretFileResult ReadSecretFile(const std::filesystem::path& path) {
    SecretFileResult result;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        result.error = PathText(path) + " does not exist or is not a file";
        return result;
    }
#ifndef _WIN32
    const auto perms = std::filesystem::status(path, ec).permissions();
    constexpr auto kOthers = std::filesystem::perms::group_all | std::filesystem::perms::others_all;
    if (!ec && (perms & kOthers) != std::filesystem::perms::none) {
        result.error = PathText(path) + " can be read by other users; run chmod 600 on it";
        return result;
    }
#endif
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        result.error = PathText(path) + " cannot be read";
        return result;
    }
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        result.error = PathText(path) + " is empty";
        return result;
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    result.secret = text.substr(first, last - first + 1);
    return result;
}

namespace {

enum class Rights { OwnerOnly, AsBefore };

std::string WriteWhole(const std::filesystem::path& path, const std::string& text, bool to_disk, Rights rights) {
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return ec.message();
    auto fresh = path;
    fresh += ".new";
#ifdef _WIN32
    const auto failed = [] { return std::system_category().message(static_cast<int>(GetLastError())); };
    const HANDLE file = CreateFileW(fresh.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return failed();
    DWORD written = 0;
    const bool whole = WriteFile(file, text.data(), static_cast<DWORD>(text.size()), &written, nullptr) &&
                       written == text.size() && (!to_disk || FlushFileBuffers(file));
    std::string error = whole ? "" : failed();
    CloseHandle(file);
    const DWORD how = MOVEFILE_REPLACE_EXISTING | (to_disk ? MOVEFILE_WRITE_THROUGH : 0);
    // Of the two only ReplaceFile keeps the rights of the old file, and it needs one
    const bool keep = rights == Rights::AsBefore && std::filesystem::exists(path, ec);
    if (whole && !(keep ? ReplaceFileW(path.c_str(), fresh.c_str(), nullptr, 0, nullptr, nullptr)
                        : MoveFileExW(fresh.c_str(), path.c_str(), how))) {
        error = failed();
    }
#else
    const auto failed = [] { return std::generic_category().message(errno); };
    std::filesystem::remove(fresh, ec);  // an old one could have other rights
    struct stat old {};
    const bool keep = rights == Rights::AsBefore && stat(path.c_str(), &old) == 0;
    const mode_t mode = rights == Rights::OwnerOnly || keep ? S_IRUSR | S_IWUSR : 0666;  // 0666: less the umask
    const int file = open(fresh.c_str(), O_WRONLY | O_CREAT | O_EXCL, mode);
    if (file < 0) return failed();
    std::string error;
    if (keep) {
        // Another owner's file stays theirs when this program may do that
        if (old.st_uid != geteuid() || old.st_gid != getegid()) (void)!fchown(file, old.st_uid, old.st_gid);
        if (fchmod(file, old.st_mode & 07777) != 0) error = failed();
    }
    for (size_t done = 0; error.empty() && done < text.size();) {
        const auto count = write(file, text.data() + done, text.size() - done);
        if (count > 0) {
            done += static_cast<size_t>(count);
        } else if (count == 0 || errno != EINTR) {
            error = failed();
        }
    }
    if (to_disk && error.empty() && fsync(file) != 0) error = failed();
    if (close(file) != 0 && error.empty()) error = failed();
    if (error.empty() && rename(fresh.c_str(), path.c_str()) != 0) error = failed();
#endif
    if (!error.empty()) std::filesystem::remove(fresh, ec);
    return error;
}

}  // namespace

std::string WriteSecretFile(const std::filesystem::path& path, const std::string& text, bool to_disk) {
    return WriteWhole(path, text, to_disk, Rights::OwnerOnly);
}

std::string RewriteFile(std::filesystem::path path, const std::string& text) {
    std::error_code ec;
    for (int links = 0; std::filesystem::is_symlink(path, ec); ++links) {
        if (links == 40) return PathText(path) + " is a link that leads to itself";
        const auto to = std::filesystem::read_symlink(path, ec);
        if (ec) return ec.message();
        path = path.parent_path() / to;
    }
    return WriteWhole(path, text, false, Rights::AsBefore);
}

}  // namespace cyxwiz::servernode::core
