// closed_in.h - a job's program, closed in: on Windows it runs in a container of its own (an
// AppContainer), and gets to nothing but what is opened to it here. Linux and macOS have no
// such thing here yet; their jobs train with the rights of the node.
#pragma once

#include "core/child_process.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::servernode::core {

#ifdef _WIN32
inline constexpr bool kClosesJobsIn = true;
#else
inline constexpr bool kClosesJobsIn = false;
#endif

// What one job may take of this computer
struct JobBounds {
    std::uint64_t memory = 0;  // bytes of its program
    std::uint64_t disk = 0;    // bytes that its program writes
};

// The container of one run, under a name that no other ever had. Windows keeps a list of them:
// this one is taken off it at the end, or by DeleteLeftContainers when the node did not get there.
// Both throw std::runtime_error when Windows does not do it.
class JobContainer {
public:
    // `data_root`: the node's folder, where its name is as long as Windows knows it
    explicit JobContainer(const std::filesystem::path& data_root);
    ~JobContainer();  // after its program has ended
    JobContainer(const JobContainer&) = delete;
    JobContainer& operator=(const JobContainer&) = delete;

    // The program may read and write all that is in this folder, now and later, and no container
    // of before it any more. It is made when it is not there.
    void Open(const std::filesystem::path& folder) const;

    // The variables that lead what its libraries keep for a user into `folder`
    std::vector<std::pair<std::string, std::string>> KeepsItsFilesIn(const std::filesystem::path& folder) const;

    cyxwiz::core::ClosedIn With(std::uint64_t memory) const;

private:
    std::string name_;
    std::filesystem::path noted_;  // the file with its name
    std::string sid_;
};

// Lets the programs of jobs read the job program and the libraries beside it, and those beside
// the ones that this process uses, for they are the same. No other file in these folders. Only
// where that is not so yet. Returns the files and folders it opened. Throws std::runtime_error when
// this account may not open the program itself.
std::vector<std::filesystem::path> OpenProgramToJobs(const std::filesystem::path& program);

// Takes the containers off Windows's list that a node left there when it was ended. Only when no
// other node uses `data_root`.
void DeleteLeftContainers(const std::filesystem::path& data_root);

}  // namespace cyxwiz::servernode::core
