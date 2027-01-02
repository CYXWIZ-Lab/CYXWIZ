// node_memory.h - what the node remembers over a restart: whose it is, what it
// lends, whether it takes part and which models it serves. The node alone reads and writes the file;
// the window and the commands ask the node.
#pragma once

#include "core/path_trial.h"
#include "core/secret_file.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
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
    bool not_closed_in = false;  // lent also where jobs on it cannot be closed in
    bool operator==(const ChosenDevice&) const = default;
};

// A model that the node serves, for its owner's own programs. Its file stays where it is.
struct ServedModel {
    std::string id;
    std::string name;
    std::string path;    // UTF-8
    std::string format;  // "cyxmodel", "onnx", "gguf"
    int gpu_layers = 0;    // of a language model; 0: none
    int context_size = 0;  // the same; 0: the usual one
    std::uint64_t file_bytes = 0;  // the file as it was when the model was loaded
    std::int64_t file_time = 0;
    std::uint64_t memory = 0;  // what it took, in bytes; 0: it was not loaded
    bool operator==(const ServedModel&) const = default;
};

struct NodeMemory {
    std::string server;    // the central server that knows this node by node_id and sign_in
    std::string accounts;  // the accounts service that gave sign_in and machine_key
    std::string node_id;  // empty until a server gave it one
    std::string sign_in;  // the owner's token
    // What the server's tickets are checked with (its public keys), so that who reserved this
    // node still gets in when it starts while the server is away
    std::vector<std::string> ticket_keys;
    bool takes_part = false;
    std::int64_t offline_since = 0;  // by its owner's choice, who still lends it (Unix time); 0: not
    std::vector<ChosenDevice> devices;  // in the order the owner sees them
    PathTrials trials;                  // which paths of this machine train closed in
    // This machine in its owner's account, at the accounts service
    std::string machine_id;
    std::string machine_key;      // renews the sign-in; empty: not registered there
    std::string machine_account;  // whose machine it is there, as the sign-in names them
    std::vector<ServedModel> models;  // that come back by themselves
    std::string signed_out;       // why the service ended the sign-in, in its words; empty: it did not
    bool operator==(const NodeMemory&) const = default;
};

class NodeMemoryFile {
public:
    // An empty path remembers for this run only (a system without a profile).
    // `write` returns what went wrong; tests put in a disk of their own.
    using Writer = std::function<std::string(const std::filesystem::path&, const std::string&)>;
    explicit NodeMemoryFile(std::filesystem::path path = {}, Writer write = WriteSecretFileToDisk)
        : path_(std::move(path)), write_(std::move(write)) {}
    ~NodeMemoryFile() { Finish(); }

    // Reads the file. What the node got at another server, or from another accounts
    // service, is for those alone: only what it knows of this machine and the models are kept
    // then, in the file after Save(). A file from before `accounts` was in it belongs to the ones
    // given here.
    NodeMemory Load(const std::string& server, const std::string& accounts);
    // Load alone writes nothing: a second node started by mistake must not
    // change the first one's file.
    void Save();

    NodeMemory Get() const;
    // Changes what is remembered. When that is news, a thread of its own writes
    // the file: a disk can take a minute, and the heartbeats must not wait for it.
    void Change(const std::function<void(NodeMemory&)>& change);
    // Waits until the file holds what is remembered. False: not within `limit`.
    bool Saved(std::chrono::milliseconds limit) const;
    // The node ends: writes what is not written yet, however long the disk takes.
    // Before the next node starts, which reads this file.
    void Finish();

private:
    void Write();

    std::filesystem::path path_;
    Writer write_;
    mutable std::mutex mutex_;
    mutable std::condition_variable news_;
    NodeMemory memory_;
    std::uint64_t changes_ = 0;
    std::uint64_t written_ = 0;  // the change the file holds
    bool over_ = false;
    std::thread writer_;
};

}  // namespace cyxwiz::servernode::core
