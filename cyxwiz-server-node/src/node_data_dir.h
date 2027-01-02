#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <optional>
#include <string>
#include <filesystem>
#include <system_error>
#include <vector>

namespace cyxwiz::servernode {

// The folder an environment variable names, or none. A user's name, and so their
// folder's, can have letters that the code page of Windows lacks.
inline std::filesystem::path FolderInVariable(const char* variable) {
#ifdef _WIN32
    const wchar_t* value = _wgetenv(std::filesystem::path(variable).c_str());
#else
    const char* value = std::getenv(variable);
#endif
    return value ? std::filesystem::path(value) : std::filesystem::path();
}

// The node's own folder for what remote jobs bring and make, in
// CYXWIZ_NODE_DATA_DIR if set (put it on a data drive). It is cleaned at a
// start, so it never is the folder the owner named. Else in the user's folder
// for such data: a checkpoint has to be there after a restart of the computer,
// and the temp folder of Linux often is in memory.
inline std::filesystem::path NodeDataRoot() {
    auto base = FolderInVariable("CYXWIZ_NODE_DATA_DIR");
#if defined(__APPLE__)
    if (base.empty() && !FolderInVariable("HOME").empty()) base = FolderInVariable("HOME") / "Library" / "Caches";
#elif !defined(_WIN32)
    if (base.empty()) base = FolderInVariable("XDG_CACHE_HOME");
    if (base.empty() && !FolderInVariable("HOME").empty()) base = FolderInVariable("HOME") / ".cache";
#endif
    return (base.empty() ? std::filesystem::temp_directory_path() : base) / "cyxwiz-node";
}

// The node's own folder in the user's profile: its sign-in and its log. Empty when
// the system names no profile.
inline std::filesystem::path NodeUserDir() {
#ifdef _WIN32
    const auto base = FolderInVariable("APPDATA");
    return base.empty() ? base : base / "CyxWiz" / "server-node";
#elif defined(__APPLE__)
    const auto home = FolderInVariable("HOME");
    return home.empty() ? home : home / "Library" / "Application Support" / "CyxWiz" / "server-node";
#else
    auto base = FolderInVariable("XDG_CONFIG_HOME");
    if (base.empty()) {
        base = FolderInVariable("HOME");
        if (base.empty()) return base;
        base /= ".config";
    }
    return base / "cyxwiz" / "server-node";
#endif
}

// Where the node's log goes. `setting`: logging.file; a relative path starts at the
// settings file's folder, empty is server-node.log in the node's own folder.
inline std::filesystem::path NodeLogFile(const std::string& setting, const std::string& config_path) {
    if (setting.empty()) return NodeUserDir() / "logs" / "server-node.log";
    const std::filesystem::path file(setting);
    return file.is_relative() ? std::filesystem::path(config_path).parent_path() / file : file;
}

// A job's name as a folder's: never the folder of another name, also where a disk does not tell
// small letters from large ones, and never too long for Windows.
std::string NodeJobFolder(const std::string& job_id);

// What a job's program made can be in the way of who looks for it: names and paths that Windows
// takes only in its own form, and folders that let nobody in. Both go on after such a one.
//
// Deletes it, as far as that can be, and says in the log what stays.
void DeleteOfJob(const std::filesystem::path& path);
// The bytes of a file, or of all that is in a folder. `all`: false when a folder let nobody in.
std::uint64_t BytesOfJob(const std::filesystem::path& path, bool& all);

// The dataset files a remote job fetched. Removed when the job finishes.
inline std::filesystem::path NodeJobDataDir(const std::string& job_id) {
    return NodeDataRoot() / "jobs" / NodeJobFolder(job_id);
}

// A job's resume checkpoints (TOFIX118 P4e-3): kept apart from its fetched
// datasets so they survive the job's cleanup; removed once the job succeeds.
// A job re-sent with the same id (node restart, Engine reconnect) resumes
// from them.
inline std::filesystem::path NodeJobCheckpointDir(const std::string& job_id) {
    return NodeDataRoot() / "checkpoints" / NodeJobFolder(job_id);
}

// A job's trained model, until its Engine can no longer fetch it.
inline std::filesystem::path NodeJobModelDir(const std::string& job_id) {
    return NodeDataRoot() / "models" / NodeJobFolder(job_id);
}

// What the jobs of a reservation compiled for its device, for the next one of them. Nobody
// else's job runs it: it goes with the reservation.
inline std::filesystem::path NodeKernelDir(const std::string& reservation_id) {
    return NodeDataRoot() / "kernels" / NodeJobFolder(reservation_id);
}

// The log of the program that trains a job: one for each run, so that a job sent again does
// not take away what its last run ended with.
inline std::filesystem::path NewJobLogFile(const std::string& job_id) {
    const auto now = std::chrono::system_clock::now();
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    char when[32] = {};
    std::strftime(when, sizeof(when), "%Y%m%d-%H%M%S", &local);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    return NodeDataRoot() / "logs" / (NodeJobFolder(job_id) + "-" + when + "-" + std::to_string(1000 + ms).substr(1) + ".log");
}

// Why a write to one of the node's files failed, for whoever sent the job. Ask at
// once: the next call to the system forgets it.
inline std::string WhyNotWritten() {
    const int error = errno;
    if (error == ENOSPC) return "the disk of this node is full";
    return error ? std::generic_category().message(error) : std::string("the disk of this node did not take it");
}

// How the node looks at a disk. A test gives another answer.
inline std::function<std::filesystem::space_info(const std::filesystem::path&, std::error_code&)>& LookAtDisk() {
    static std::function<std::filesystem::space_info(const std::filesystem::path&, std::error_code&)> look =
        [](const std::filesystem::path& folder, std::error_code& ec) { return std::filesystem::space(folder, ec); };
    return look;
}

// How many bytes jobs may still bring to `folder`, which may not be there yet: a tenth of the
// disk stays free for whoever owns this computer, or 10 GB of a large one. None: the disk does
// not say.
inline std::optional<std::uint64_t> RoomForJobs(const std::filesystem::path& folder) {
    std::error_code ec;
    auto disk = LookAtDisk()(folder, ec);
    for (auto at = folder; ec == std::errc::no_such_file_or_directory && at.has_relative_path();) {
        at = at.parent_path();
        disk = LookAtDisk()(at, ec);
    }
    if (ec) return std::nullopt;
    const std::uint64_t kept = std::min<std::uint64_t>(disk.capacity / 10, 10ull << 30);
    return disk.available > kept ? disk.available - kept : 0;
}

inline constexpr const char* kDiskIsFull = "the disk of this node is full, up to what it keeps free for its owner";

// Why a job may not bring this many bytes more to `folder`; empty: it may.
inline std::string NoRoomFor(const std::filesystem::path& folder, std::uint64_t bytes) {
    const auto room = RoomForJobs(folder);
    if (!room || bytes <= *room) return {};  // no answer: the write says it
    if (*room >> 20 == 0) return kDiskIsFull;
    return "the disk of this node has room for " + std::to_string(*room >> 20) + " MB more, beside what it keeps free";
}

// Why this node can take no job's data at all; empty: it can. `spare`: so much more has to be free.
inline std::string DiskProblem(std::uint64_t spare = 1ull << 20) {
    std::optional<std::uint64_t> room;
    try {
        room = RoomForJobs(NodeDataRoot());
    } catch (const std::filesystem::filesystem_error&) {  // the user's temporary folder is gone
    }
    if (!room) return "the disk for the data of jobs does not answer";
    return *room < spare ? kDiskIsFull : "";
}

// Why nobody is offered this node for its disk. One that was full needs 1 GB to spare: else the
// node would come and go with every heartbeat. Who has it reserved needs no more than some room.
inline std::string DiskKeepsItOffOffer() {
    static std::atomic<bool> before{false};
    const auto problem = DiskProblem(before ? 1ull << 30 : 1ull << 20);
    before = !problem.empty();
    return problem;
}

// So much is written between two looks at the disk
inline constexpr std::uint64_t kBetweenLooksAtDisk = 64ull << 20;

// How long a job that did not finish can still go on from its checkpoints here, and how long
// the logs of its runs stay.
inline constexpr std::chrono::hours kNodeCheckpointsKept{24 * 7};

// The job came back: its checkpoints are not among those that nobody comes back for.
inline void UseJobCheckpoints(const std::string& job_id) {
    std::error_code none_yet;
    std::filesystem::last_write_time(NodeJobCheckpointDir(job_id), std::filesystem::file_time_type::clock::now(), none_yet);
}

// Folders and files that a job's program works with while this lives. Nothing else tells that
// they are in use: the program can give them any date. Deleting in there meanwhile, it could
// lead the node out to the owner's files.
class UsedByJob {
public:
    explicit UsedByJob(std::vector<std::filesystem::path> paths);
    ~UsedByJob();
    UsedByJob(const UsedByJob&) = delete;
    UsedByJob& operator=(const UsedByJob&) = delete;

private:
    std::vector<std::filesystem::path> paths_;
};

// Deletes checkpoints nobody came back for, and old logs, but for what a job uses.
// `starting`: no job runs yet, so what a crash left of fetched data, models and kernels
// belongs to no job any more.
void DeleteLeftoversOfJobs(const std::filesystem::path& root, bool starting);

}  // namespace cyxwiz::servernode
