#pragma once

// This node's part in a training group.
//
// Several nodes train one model in rounds (tested by CyxWiz; not offered to
// users). A group worker joins its
// group's coordinator with a ticket, builds the job's model once, and then,
// round after round, receives the group's state, trains on the rows it is
// leased until the round's time is up and sends back the change it made.
//
// In a pipeline job the model is cut into stages instead, one per worker: the
// worker builds only its stage and, over one stream to the coordinator for
// the whole job, takes each step's activation (or rows, the first stage),
// sends its output on, takes the gradient back and sends its input's
// gradient back, and sends its whole state when a checkpoint is due. A step's
// batch travels in pieces when the model allows it, so that the stages work at
// the same time; each steps its optimizer once a batch. When the
// stream breaks, or the coordinator ends it because another stage dropped, the
// worker keeps its stage built, joins again and is restored to the job's last
// checkpoint, with every other stage.
//
// Every call is opened by this node. The worker runs on a thread of its own,
// which is the only thread that touches the model; while a stage trains, two
// more read and write its stream (stage_link.h).

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace grpc {
class ClientContext;
}

namespace cyxwiz::servernode {

struct GroupWorkerOptions {
    std::string coordinator_address;  // host:port, or https://host:port
    std::string ticket;               // never logged
    std::string node_version;
    std::string cloud_gateway;        // where data parts in CyxCloud are read from (CloudDatasetFetcher)
    // Selects this node's compute device for the training run that follows.
    // Called on the worker's thread before the model is built and before
    // every round. Empty: the node's own route (NodeJobRoute).
    std::function<void()> select_device;
    // The longest wait between two attempts to reach the coordinator.
    double retry_seconds_max = 30.0;
    // The most memory a pipeline stage may hold on this node for its weights,
    // gradients, optimizer state and activations (the program itself is not
    // counted): on a GPU with its own memory in that memory alone, where the
    // optimizer's state may go to the host's memory to keep it; else on the
    // device and in the host's memory together. 0: no limit. A stage
    // that needs more is refused before it is built; one that passes it while
    // training stops, and the job with it. A job in rounds is refused when
    // this is set: rounds do not keep a cap yet.
    uint64_t memory_cap_bytes = 0;
};

// A memory cap as a command line gives it: whole megabytes (1024 x 1024
// bytes) above 0. False when `text` is not one.
bool ParseMemoryCapMb(const char* text, uint64_t& bytes);

enum class GroupWorkerState {
    NotStarted,
    Joining,
    BuildingModel,   // building the model and timing a few steps
    MeasuringLink,   // the coordinator measures this node's link
    GettingModel,    // sending or fetching the group's starting state; a pipeline
                     // stage: waiting for the state to start from, and taking it
    WaitingForRound,
    ReceivingState,
    Training,
    SendingUpdate,
    Finished,        // the job ended, or this node was stopped
    Removed,         // the group's coordinator took this node out
    Failed,          // this node could not go on
};

const char* GroupWorkerStateName(GroupWorkerState state);

struct GroupWorkerStatus {
    GroupWorkerState state = GroupWorkerState::NotStarted;
    std::string text;            // the reason, for Finished / Removed / Failed
    std::string group_id;
    uint64_t round = 0;
    uint64_t steps_this_round = 0;
    uint64_t samples_this_round = 0;
    double samples_per_second = 0.0;
    double last_loss = 0.0;
    uint64_t rounds_joined = 0;
    uint64_t updates_refused = 0;
    uint64_t parts_fetched = 0;  // data parts downloaded from CyxCloud
    uint64_t bytes_fetched = 0;
    uint64_t state_values = 0;   // values exchanged each round (a pipeline stage: its values)
    // A pipeline job: this worker's stage (0, 1, ...) of `stages`, and the
    // last step it trained or was restored to. 0 stages: a job in rounds.
    uint32_t stage = 0;
    uint32_t stages = 0;
    uint64_t stage_steps = 0;
    uint64_t stage_restores = 0;  // times it was put back to a checkpoint, or to the start
    // The stage's memory: the estimate it was let in on (0: not estimated,
    // which takes a cap or a GPU whose own memory is known) and the most it
    // held so far.
    uint64_t stage_memory_estimate = 0;
    uint64_t stage_memory_peak = 0;
    // The link as the coordinator measured it (0 until measured).
    double up_mbit = 0.0;
    double down_mbit = 0.0;
    double latency_ms = 0.0;
};

class GroupWorker {
public:
    explicit GroupWorker(GroupWorkerOptions options);
    ~GroupWorker();
    GroupWorker(const GroupWorker&) = delete;
    GroupWorker& operator=(const GroupWorker&) = delete;

    // Runs the worker on a thread of its own.
    void Start();
    // Ends the round in progress, tells the coordinator and returns when the
    // worker's thread is done.
    void Stop();
    // The worker itself: returns when the job ends, this node is removed or
    // stopped, or it cannot go on. For a caller that brings its own thread.
    void Run();

    GroupWorkerStatus Status() const;
    bool Done() const;

private:
    class Session;
    void Set(GroupWorkerState state, const std::string& text = {});
    void Update(const std::function<void(GroupWorkerStatus&)>& change);
    // False when Stop was called while waiting.
    bool Wait(double seconds);
    void Track(grpc::ClientContext* context);

    GroupWorkerOptions options_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    GroupWorkerStatus status_;
    grpc::ClientContext* active_call_ = nullptr;  // cancelled by Stop
    std::function<void()> cancel_fetch_;           // likewise, a CyxCloud download
    friend class Session;
};

}  // namespace cyxwiz::servernode
