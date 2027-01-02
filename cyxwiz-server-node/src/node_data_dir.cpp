// node_data_dir.cpp - what jobs leave in the node's folders: counted, and deleted again
#include "node_data_dir.h"

#include "core/path_text.h"
#include "core/sha256_digest.h"
#include "core/utf8_text.h"

#include <spdlog/spdlog.h>

#include <cctype>
#include <mutex>
#include <set>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace cyxwiz::servernode {

namespace fs = std::filesystem;

namespace {

// As Windows follows it letter by letter, whatever its length and its last letter
fs::path WholePath(const fs::path& path) {
#ifdef _WIN32
    const auto whole = fs::absolute(path).lexically_normal().wstring();
    if (whole.starts_with(L"\\\\?\\")) return whole;
    return whole.starts_with(L"\\\\") ? L"\\\\?\\UNC" + whole.substr(1) : L"\\\\?\\" + whole;
#else
    return path;
#endif
}

// Gives `each` all that is in the folder `top`, a folder after what is in it, and `top` last.
// It asks a folder before it goes in: one that lets nobody in would end the way through the others.
// False: there was such a one.
template <class Each>
bool GoThrough(const fs::path& top, Each each) {
    bool all = true;
    std::error_code ec;
    fs::path inside = top;
    const auto leave_for = [&](const fs::path& folder) {
        for (; inside.native() != folder.native(); inside = inside.parent_path()) each(inside);
    };
    for (fs::recursive_directory_iterator at(top, ec), end; !ec && at != end; at.increment(ec)) {
        const auto path = at->path();
        leave_for(path.parent_path());
        std::error_code closed;
        if (at->symlink_status(closed).type() == fs::file_type::directory) {
            fs::directory_iterator look(path, closed);
            if (!closed) {
                inside = path;
                continue;
            }
        }
        all = all && !closed;
        at.disable_recursion_pending();
        each(path);
    }
    leave_for(top);
    each(top);
    return all && !ec;
}

// Of a file, with what Windows keeps beside it under the same name. `all` becomes false when it lets nobody look.
std::uint64_t BytesOf(const fs::path& path, [[maybe_unused]] bool& all) {
#ifdef _WIN32
    std::uint64_t bytes = 0;
    WIN32_FIND_STREAM_DATA part;
    const HANDLE parts = FindFirstStreamW(path.c_str(), FindStreamInfoStandard, &part, 0);
    if (parts == INVALID_HANDLE_VALUE) {
        if (GetLastError() != ERROR_ACCESS_DENIED) return 0;  // a folder, or gone
        all = false;
        std::error_code no_file;
        const auto listed = fs::file_size(path, no_file);  // the folder it is in tells this much
        return no_file ? 0 : listed;
    }
    do {
        bytes += static_cast<std::uint64_t>(part.StreamSize.QuadPart);
    } while (FindNextStreamW(parts, &part));
    FindClose(parts);
    return bytes;
#else
    std::error_code gone;
    if (!fs::is_regular_file(fs::symlink_status(path, gone))) return 0;
    const auto bytes = fs::file_size(path, gone);
    return gone ? 0 : bytes;
#endif
}

#ifndef _WIN32
// A folder with all in it, whoever it lets in and however deep it is: each folder in it is moved up
// to the top before it is emptied, so no path becomes too long. `remove` deletes one thing.
template <class Remove>
void DeleteFolder(const fs::path& top, Remove remove) {
    const auto open = [](const fs::path& folder) {
        std::error_code stays_closed;
        fs::permissions(folder, fs::perms::owner_all, fs::perm_options::add | fs::perm_options::nofollow, stays_closed);
    };
    std::size_t moved = 0;
    std::vector<fs::path> folders{top};
    open(top);
    while (!folders.empty()) {
        const auto folder = std::move(folders.back());
        folders.pop_back();
        std::vector<fs::path> files;
        std::error_code ec;
        for (fs::directory_iterator at(folder, ec), end; !ec && at != end; at.increment(ec)) files.push_back(at->path());
        for (const auto& path : files) {
            std::error_code gone;
            if (fs::symlink_status(path, gone).type() != fs::file_type::directory) {
                remove(path);
                continue;
            }
            open(path);
            if (folder == top) {
                folders.push_back(path);
                continue;
            }
            std::error_code taken;
            fs::path up;
            do {
                up = top / std::to_string(moved++);
                fs::rename(path, up, taken);
            } while (taken == std::errc::directory_not_empty || taken == std::errc::file_exists || taken == std::errc::not_a_directory);
            if (!taken) folders.push_back(up);
        }
        if (folder != top) remove(folder);
    }
    remove(top);
}
#endif

std::mutex g_used_mutex;
std::multiset<fs::path> g_used;

fs::path Plain(const fs::path& path) { return fs::absolute(path).lexically_normal(); }

}  // namespace

UsedByJob::UsedByJob(std::vector<fs::path> paths) : paths_(std::move(paths)) {
    for (auto& path : paths_) path = Plain(path);
    std::lock_guard<std::mutex> lock(g_used_mutex);
    g_used.insert(paths_.begin(), paths_.end());
}

UsedByJob::~UsedByJob() {
    std::lock_guard<std::mutex> lock(g_used_mutex);
    for (const auto& path : paths_) g_used.erase(g_used.find(path));
}

std::string NodeJobFolder(const std::string& job_id) {
    constexpr std::size_t kLongest = 48;
    std::string folder;
    for (const unsigned char c : job_id) {
        folder.push_back(c < 128 && (std::isalnum(c) || c == '-') ? static_cast<char>(std::tolower(c)) : '_');
    }
    if (folder == job_id && folder.size() > 4 && folder.size() <= kLongest) return folder;  // "nul" is no folder
    std::string digest, error;
    Sha256Hasher hasher;
    if (!hasher.Update(job_id, error) || !hasher.Finish(digest, error)) throw std::runtime_error(error);
    return folder.substr(0, kLongest - 17) + "~" + digest.substr(0, 16);
}

std::uint64_t BytesOfJob(const fs::path& path, bool& all) {
    std::uint64_t bytes = 0;
    const auto whole = WholePath(path);
    std::error_code gone;
    if (fs::symlink_status(whole, gone).type() != fs::file_type::directory) return BytesOf(whole, all);
    all = GoThrough(whole, [&](const fs::path& one) { bytes += BytesOf(one, all); }) && all;
    return bytes;
}

void DeleteOfJob(const fs::path& path) {
    fs::path stays;
    std::error_code why;
    const auto remove = [&](const fs::path& one) {
        std::error_code failed;
        if (fs::remove(one, failed) || !failed) return true;
        if (stays.empty()) {  // the folders it is in stay after it
            stays = one;
            why = failed;
        }
        return false;
    };
    const auto whole = WholePath(path);
    std::error_code has_more;
    if (fs::remove(whole, has_more) || !has_more) return;  // a file, a link, an empty folder, or nothing
#ifdef _WIN32
    GoThrough(whole, remove);
#else
    DeleteFolder(whole, remove);
#endif
    if (!stays.empty()) {
        spdlog::warn("What a job left cannot be deleted now: {} ({}). If it stays, an administrator of this computer can "
                     "delete it", PathText(stays), core::Utf8(why.message()));
    }
}

void DeleteLeftoversOfJobs(const fs::path& root, bool starting) {
    if (starting) {
        for (const char* folder : {"jobs", "models", "kernels", "groups"}) DeleteOfJob(root / folder);
    }
    const auto now = fs::file_time_type::clock::now();
    const auto oldest = now - kNodeCheckpointsKept;
    std::vector<fs::path> old;
    for (const char* folder : {"checkpoints", "logs"}) {
        std::error_code ec;
        for (fs::directory_iterator kept(root / folder, ec), end; !ec && kept != end; kept.increment(ec)) {
            std::error_code not_told;
            const auto changed = fs::last_write_time(kept->path(), not_told);
            if (not_told) continue;
            // No time to come: a job's program can give its folder any, and a clock can have been wrong
            if (changed > now + std::chrono::hours(24)) fs::last_write_time(kept->path(), now, not_told);
            if (changed < oldest || not_told) old.push_back(kept->path());
        }
    }
    for (const auto& path : old) {
        {
            std::lock_guard<std::mutex> lock(g_used_mutex);
            if (g_used.count(Plain(path)) > 0) continue;
        }
        DeleteOfJob(path);
    }
}

}  // namespace cyxwiz::servernode
