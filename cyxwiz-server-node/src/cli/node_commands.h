// node_commands.h - cyxwiz-node: the node's commands for a terminal and for
// scripts. They ask the node that runs on this machine and print its words.
#pragma once

#include "core/start_with_computer.h"
#include "daemon.grpc.pb.h"

#include <filesystem>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::servernode::cli {

// What a script can count on
enum Exit { kDone = 0, kRefused = 1, kWrongUse = 2, kNoNode = 3 };

struct Terminal {
    std::ostream& out;
    std::ostream& err;
    // Asks the person in front of it; `hidden`: what is typed does not show.
    // Nothing when nobody is there to answer.
    std::function<std::optional<std::string>(const std::string& question, bool hidden)> ask;
    // The person pressed Ctrl+C
    std::function<bool()> interrupted = [] { return false; };
    // What this system starts by itself; null: it has no place for that
    core::StartWithComputer* start_with_computer = nullptr;
    // The folder of the node's program
    std::filesystem::path programs;
};

// `arguments` without the program's name
int Run(const std::vector<std::string>& arguments, const Terminal& terminal);

// Of the machine's devices the one that `name` means: its number in the list,
// "cpu", "gpu", or a part of its name. Empty when none or several fit, with the
// reason in `problem`.
std::optional<int> FindDevice(const google::protobuf::RepeatedPtrField<cyxwiz::daemon::NodeDevice>& devices,
                              const std::string& name, std::string& problem);

std::string Grouped(std::uint64_t number);               // 6048 -> "6,048"
std::string Took(std::int64_t seconds);                  // "40 s", "31 min", "2 h 5 min"
std::string When(std::int64_t at, std::int64_t now);     // "Today 17:05", "Yesterday 09:12", "24 Dec 17:05"

}  // namespace cyxwiz::servernode::cli
