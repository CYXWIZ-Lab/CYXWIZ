// node_memory.h - what the node remembers over a restart: whose it is, what it
// lends and whether it takes part. The node alone reads and writes the file;
// the window and the commands ask the node.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

// A device of this machine as its owner chose to lend it, or not
struct ChosenDevice {
    bool gpu = false;
    int device_id = 0;  // in the window's list
    std::string name;
    bool lent = false;
    std::uint64_t memory_total_mb = 0;  // a card's; 0: not given
    std::uint64_t memory_lent_mb = 0;
    int cores_lent = 0;
    int priority = 0;
    bool operator==(const ChosenDevice&) const = default;
};

struct NodeMemory {
    std::string server;   // the central server that knows this node by node_id and sign_in
    std::string node_id;  // empty until a server gave it one
    std::string sign_in;  // the owner's token
    bool takes_part = false;
    std::vector<ChosenDevice> devices;  // in the order the owner sees them
    bool operator==(const NodeMemory&) const = default;
};

class NodeMemoryFile {
public:
    // An empty path remembers for this run only (a system without a profile).
    explicit NodeMemoryFile(std::filesystem::path path = {}) : path_(std::move(path)) {}

    // Reads the file. What another server gave the node is of no use to
    // `server`: only the choice of devices is kept then.
    NodeMemory Load(const std::string& server);

    NodeMemory Get() const;
    // Changes what is remembered, and writes the file when that is news. False:
    // it could not be written; the change counts for this run.
    bool Change(const std::function<void(NodeMemory&)>& change);

private:
    std::filesystem::path path_;
    mutable std::mutex mutex_;
    NodeMemory memory_;
};

}  // namespace cyxwiz::servernode::core
