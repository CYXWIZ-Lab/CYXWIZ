// node_log.h - the daemon's log: the console, a file, and the last lines kept for
// the window and the terminal version
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

struct NodeLogLine {
    std::uint64_t number = 0;  // counts up from 1 while the daemon runs
    std::int64_t time = 0;     // Unix seconds
    std::string level;         // trace, debug, info, warning, error, critical
    std::string text;
};

// Where logging.file points: a relative path starts at the settings file's folder;
// empty is server-node.log in the node's own folder of the user's profile.
std::filesystem::path NodeLogFile(const std::string& setting, const std::string& config_path);

// Sends this process's log, and the compute library's, to the console, to `file`
// (10 MB each, the last five kept) and to the lines below. False when the file
// cannot be written: the log then goes on without it and says why.
bool StartNodeLog(const std::filesystem::path& file, const std::string& level);

// trace, debug, info, warn, error or off. False, with nothing changed, for another word.
bool SetNodeLogLevel(const std::string& level);

// Up to `most` of the newest kept lines after line number `after`, oldest first, of
// `lowest_level` ("" = every level) or more serious.
std::vector<NodeLogLine> NodeLogLines(std::uint64_t after, std::size_t most, const std::string& lowest_level = {});

}  // namespace cyxwiz::servernode::core
