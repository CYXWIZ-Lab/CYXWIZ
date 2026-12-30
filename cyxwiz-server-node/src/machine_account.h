// machine_account.h - this machine in its owner's CyxWiz account: its entry on
// the website's Devices page, and the key that renews the node's sign-in.
#pragma once

#include "auth/account_service.h"
#include "core/node_memory.h"
#include "core/node_status.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::servernode {

class NodeClient;

// It has a thread of its own, so that a slow accounts service never holds up
// the heartbeats to the central server, nor who asks the node something.
class MachineAccount {
public:
    using FindDevices = std::function<std::vector<core::ChosenDevice>()>;

    // `name`: what the owner reads there; empty: the computer's own name.
    // `interval`: between two signs of life, and before a failed call is tried again.
    MachineAccount(NodeClient& node, core::NodeMemoryFile& memory, std::string name, FindDevices find_devices,
                   std::chrono::milliseconds interval = std::chrono::seconds(30));
    ~MachineAccount() { Stop(); }

    void Start();
    void Stop();  // the machine shows as offline from then on

    // The account of the present sign-in lists this machine
    bool Known() const;
    // What the owner reads there
    const std::string& Name() const { return name_; }
    // Why it does not yet, for the owner; empty: it was not asked, or not refused
    std::string Problem() const;

    // The owner signs this machine in on the website, with a code that it shows.
    auth::ServiceAnswer AskForCode();
    // Asks once for the answer to that code. When it is allowed, `take` signs the
    // node in with the token and the key. False: the node does not want it (any
    // more), and the machine goes from the list that the service put it on.
    using TakeSignIn = std::function<bool(const auth::ServiceAnswer&)>;
    auth::ServiceAnswer Collect(const std::string& code_secret, const TakeSignIn& take);

private:
    using Clock = std::chrono::steady_clock;

    void Run();
    void Round();
    // The machine keeps the id it is first shown under: when an answer gets lost,
    // the account must not list it twice
    void GiveId(core::NodeMemory& memory);
    // False: try again later
    bool Register(core::NodeMemory& memory);
    bool Leave(const core::NodeMemory& memory);
    bool KeepUpToDate(core::NodeMemory& memory);
    // Sorts out why the service said no to this machine
    bool Failed(const auth::ServiceAnswer& answer, const core::NodeMemory& memory);
    void NoteAnswer(const auth::ServiceAnswer& answer);
    void NoteProblem(const auth::ServiceAnswer& answer);  // for the owner

    // Its name, what it has, and what it lends while it takes part
    nlohmann::json Describe(const core::NodeMemory& memory) const;

    NodeClient& node_;
    core::NodeMemoryFile& memory_;
    const std::string name_;
    const FindDevices find_devices_;
    const std::chrono::milliseconds interval_;

    // One at a time: a round of the thread, or Collect. So a machine that the code
    // brings into the account is not registered there a second time. Taken first.
    std::mutex round_mutex_;
    // With it held:
    nlohmann::json sent_;  // what the service last heard of this machine; null: nothing since the start
    bool said_online_ = false;
    Clock::time_point next_beat_{};
    Clock::time_point next_try_{};  // after a failure, unless there is news
    core::NodeMemory failed_with_;
    std::string refused_id_;  // the central server's id for this machine, which another one has
    Clock::time_point ask_again_{};  // for it: the other one may be gone by then
    bool answers_ = true;     // the service, to the last call
    core::SaidOnce said_;

    mutable std::mutex mutex_;  // for these
    std::condition_variable wake_;
    bool over_ = false;
    std::string problem_;
    std::thread thread_;
};

}  // namespace cyxwiz::servernode
