// closed_in.h - a job's program, closed in: it gets to nothing but what is opened to it here. On
// Windows it runs in a container of its own (an AppContainer); on Linux Landlock and a filter of
// system calls do it. macOS has no such thing here yet; its jobs train with the rights of the node.
#pragma once

#include "core/child_process.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::servernode::core {

#if defined(_WIN32) || defined(__linux__)
inline constexpr bool kClosesJobsIn = true;
#else
inline constexpr bool kClosesJobsIn = false;
#endif

// What one job may take of this computer
struct JobBounds {
    std::uint64_t memory = 0;  // bytes of its program
    std::uint64_t disk = 0;    // bytes that its program writes
};

// The container of one run. Windows knows it by a name that no other ever had, and keeps a list of
// them: this one is taken off it at the end, or by DeleteLeftContainers when the node did not get
// there. Linux keeps nothing: the program itself has the rules. Both functions throw
// std::runtime_error when the system does not do it.
class JobContainer {
public:
    // `data_root`: the node's folder, where its name is as long as Windows knows it
    explicit JobContainer(const std::filesystem::path& data_root);
    ~JobContainer();  // after its program has ended
    JobContainer(const JobContainer&) = delete;
    JobContainer& operator=(const JobContainer&) = delete;

    // The program may read and write all that is in this folder, and no container of before it any
    // more. It is made when it is not there. Before the program starts: on Linux it counts for the
    // folder that is there then, and for no other that takes its place.
    void Open(const std::filesystem::path& folder);

    // The variables that lead what its libraries keep for a user into `folder`
    std::vector<std::pair<std::string, std::string>> KeepsItsFilesIn(const std::filesystem::path& folder) const;

    // `program`: what OpenProgramToJobs returned. `cards`: false for a job on the processor, which Linux
    // then lets to no driver of a card.
    cyxwiz::core::ClosedIn With(std::uint64_t memory, std::vector<std::filesystem::path> program, bool cards) const;

private:
#ifdef _WIN32
    std::string name_;
    std::filesystem::path noted_;  // the file with its name
    std::string sid_;
#else
    std::vector<std::filesystem::path> writes_;
#endif
};

// Lets the programs of jobs read the job program and the libraries beside it, and those beside
// the ones that this process uses, for they are the same. No other file in these folders. Returns
// the files and folders it opened: on Windows, where a file keeps its rights, those that were not
// open yet; on Linux all of them, for the container. Throws std::runtime_error when this account
// may not open the program itself.
std::vector<std::filesystem::path> OpenProgramToJobs(const std::filesystem::path& program);

// Takes the containers off Windows's list that a node left there when it was ended. Only when no
// other node uses `data_root`.
void DeleteLeftContainers(const std::filesystem::path& data_root);

}  // namespace cyxwiz::servernode::core
