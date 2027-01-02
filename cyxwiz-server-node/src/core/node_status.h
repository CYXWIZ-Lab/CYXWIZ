// node_status.h - how this node is doing, in the words that its window, its
// terminal and its commands all show, so that they never contradict each other.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

// What the node knows of its central server. "Connected" is the last answer,
// not that it registered once.
struct ServerLink {
    enum class State {
        NotJoined,     // it does not take part yet, or its owner took it out
        Connecting,    // asked, or asked at once, and no answer yet
        Connected,
        NotAnswering,  // unreachable, or too slow
        NoSignInService,  // the sign-in ran out, and the service that renews it does not answer
        SignInNeeded,  // the owner's sign-in ran out, was refused or ended; reason: why, empty: it ran out
        Refused,       // it answers, and says no
    };
    State state = State::NotJoined;
    std::string reason;      // the server's or the network's own words
    std::int64_t since = 0;  // when this state began, in seconds since 1970; 0: from the start
    bool too_old = false;    // Refused for what the server is, not for whose node this is
    bool operator==(const ServerLink&) const = default;
};

struct NodeFacts {
    ServerLink link;
    std::string server;           // its address, as the owner set it
    bool signed_in = false;
    bool training_allowed = true; // the owner's setting
    bool in_group = false;        // it trains in a group, which has the machine to itself
    std::string device;           // what the next job trains on; empty: none is known
    bool device_verified = false; // and whether it passed this machine's check
    std::string devices_problem;  // why what was lent before the start cannot be lent now
    std::string disk_problem;     // why no job's data has room here
    std::string program_problem;  // why no job can be started here
    std::string program_next_step;  // and what its owner can do
    bool jobs_are_open = false;     // by its owner's word their program is not closed in
    std::vector<std::string> open_devices;  // the same, for jobs on these alone
    std::vector<std::string> left_out;      // chosen, and not lent: they do not work closed in
    std::string models_problem;   // why it serves its owner no models, though it should
    int jobs = 0;                 // that wait, load their data or train
    std::int64_t reserved_until = 0;  // 0: nobody has it reserved
    bool offline = false;         // by its owner's choice
    bool checking = false;        // its devices, on its owner's word
    std::string check_step;       // what the check does now
    bool trying = false;          // no check: only whether jobs on what is lent can be closed in
    bool on_battery = false;      // this computer, and so it may go to sleep
    // The owner's own programs on the lent card. They keep it busy since then, and so it is
    // not offered; 0: it is, as far as they go
    std::int64_t own_work_since = 0;
    int own_use = 0;              // how much of it, in percent, when that is worth saying
    std::string own_program;      // the one that uses the most; empty: not known
    std::int64_t not_free_until = 0;  // the last moment it was known to be in use, offline or without its server; 0: never
};

enum class NodeState {
    SignedOut,
    NotSetUp,        // signed in, and nothing lent yet
    NeedsAttention,  // only its owner can go on
    NoConnection,    // the server does not answer; goes on by itself
    Online,          // and free
    Training,        // for someone, or reserved by them
    Offline,         // by its owner's choice
    Checking,        // its devices
    Connecting,      // to its server: nobody knows yet
    OwnWork,         // its owner's own programs use what it lends
};

// next_step for a button, or for a command
enum class NodeStep {
    None,
    SignIn,
    ChooseDevices,  // what is lent
    CheckDevices,
    CheckOrChoose,  // either of the two before
    AllowTraining,  // in the settings
    GoOnline,
    OtherAccount,   // sign in with the one that has this machine
};

struct NodeStatus {
    NodeState state = NodeState::SignedOut;
    std::string title;      // "Online and free"
    std::string text;       // why, and what it means
    std::string next_step;  // what the owner can do; empty: nothing to do
    std::int64_t since = 0;
    NodeStep step = NodeStep::None;
    std::int64_t reserved_until = 0;  // 0: nobody has it
    bool offline = false;   // by its owner's choice, also while someone's job goes on
    std::string notice;     // to know beside it, with nothing to do; empty: nothing
};

// What it means that jobs on this device are not closed in
std::string JobsAreOpenOn(const std::string& device);

NodeStatus StatusOf(const NodeFacts& facts, std::int64_t now);

// "Go online when others may use it again: cyxwiz-node online": the step with the
// command that does it, for who reads it in a terminal
std::string StepInTerminal(NodeStep step, std::string words);

// Online or offline is the owner's choice. What they can choose now: offline (true),
// online again (false), or neither
std::optional<bool> OfflineChoice(const NodeStatus& node);
inline const char* OfflineLabel(bool offline) { return offline ? "Go offline" : "Go online"; }

// Others may use this computer now, or are about to: it must not go to sleep by itself
bool HasToStayAwake(NodeState state);

// "20:52" of today, "25 Dec 20:52" of another day, in this machine's time
std::string ClockTime(std::int64_t at, std::int64_t now);

// "cloud.example.com" of "https://cloud.example.com:443"
std::string ServerName(const std::string& address);

// How often one thing is said while it lasts: when it begins, when its words
// change, and once an hour.
class SaidOnce {
public:
    bool Say(const std::string& words, std::int64_t now) {
        if (words == words_ && now - said_ < 3600) return false;
        words_ = words;
        said_ = now;
        return true;
    }
    void Over() { words_.clear(); }

private:
    std::string words_;
    std::int64_t said_ = 0;
};

}  // namespace cyxwiz::servernode::core
