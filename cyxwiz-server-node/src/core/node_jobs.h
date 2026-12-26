// node_jobs.h - The jobs this node has and had: one list for the window, the
// terminal and the commands, with where each job is and why it ended.
#pragma once

#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::servernode::core {

enum class JobPhase { Waiting, LoadingData, Training, Paused, Finished, Stopped, Failed };

inline bool HasEnded(JobPhase phase) { return phase >= JobPhase::Finished; }
inline bool Runs(JobPhase phase) { return phase == JobPhase::Training || phase == JobPhase::Paused; }
const char* JobPhaseName(JobPhase phase);  // "waiting", "loading data", "training", ...

// What an epoch gave; not a number: not known.
struct JobEpoch {
    int epoch = 0;
    double loss = std::numeric_limits<double>::quiet_NaN();
    double accuracy = std::numeric_limits<double>::quiet_NaN();
    double validation_loss = std::numeric_limits<double>::quiet_NaN();
    double validation_accuracy = std::numeric_limits<double>::quiet_NaN();
};

struct NodeJob {
    std::string id;
    std::string name;         // what its sender calls it; can be empty
    std::string reservation;  // empty: the central server assigned it
    std::string sender;       // the Engine's address
    std::string device;       // what it trains on, by name
    std::string path;         // and how: "arrayfire_opencl device 0"
    JobPhase phase = JobPhase::Waiting;
    std::string reason_code;  // of a stopped or failed job, as the Engine gets it (TrainingFailureCode)
    std::string reason;
    JobEpoch last;  // the last whole epoch
    int epochs = 0;
    double progress = 0.0;  // 0 to 1
    std::vector<float> losses;       // the curve: of epoch losses_from, and of every losses_step-th after it
    int losses_from = 0;
    int losses_step = 1;             // grows with a long run, so that the curve stays short
    std::int64_t received_at = 0;    // seconds since 1970; 0: not yet
    std::int64_t started_at = 0;     // of the training
    std::int64_t ended_at = 0;
    double data_seconds = 0.0;       // fetching its data
    std::uint64_t change = 0;        // grows with every change of any job
    std::chrono::steady_clock::time_point written{};  // its last line in the history while it trains
};

class NodeJobs {
public:
    // The jobs are kept in `file`, one JSON object a line, and read from it now.
    // One that had not ended there was cut off with its node.
    void KeepHistoryIn(const std::filesystem::path& file);
    // The node stops: whatever has not ended ends here.
    void NodeStops();

    // A job that came; one with the same id came again and starts over.
    void Add(NodeJob job);
    // A job that did not get in. The same one asked again counts once.
    void AddRefused(NodeJob job, const std::string& reason_code, const std::string& reason);

    // Until the job trains
    void LoadsData(const std::string& id);
    void DataLoaded(const std::string& id, double seconds);
    // Stopped or Failed. The first reason stays: later ones come from the clean-up.
    void EndedBeforeRun(const std::string& id, JobPhase phase, const std::string& reason_code,
                        const std::string& reason);

    // Its run. A job that came again waits while its earlier run still ends:
    // what that one says is not about the new one, and is left out.
    void RunStarted(const std::string& id, const std::string& name, int epochs);
    void RunsOn(const std::string& id, const std::string& device, const std::string& path);
    void RunChange(const std::string& id, const std::function<void(NodeJob&)>& change);
    void EpochDone(const std::string& id, const JobEpoch& epoch);  // its loss joins the curve
    void RunEnded(const std::string& id, JobPhase phase, const std::string& reason_code = {},
                  const std::string& reason = {});

    std::vector<NodeJob> List(bool with_ended) const;  // the newest first
    std::optional<NodeJob> Find(const std::string& id) const;
    // The jobs that changed after `seen`, which moves on. Waits for one, at most `limit`.
    std::vector<NodeJob> ChangedSince(std::uint64_t& seen, std::chrono::milliseconds limit) const;

private:
    NodeJob* Current(const std::string& id, bool runs);
    void AddLocked(NodeJob job);
    void AppendHistory(const NodeJob& job);
    void WriteHistory();
    void EndLocked(NodeJob& job, JobPhase phase, const std::string& reason_code, const std::string& reason);
    void Touch(NodeJob& job);

    mutable std::mutex mutex_;
    mutable std::condition_variable changed_;
    std::vector<NodeJob> jobs_;  // the oldest first
    std::filesystem::path history_;
    std::size_t history_lines_ = 0;
    std::uint64_t change_ = 0;
};

// The daemon's list.
NodeJobs& JobsOfThisNode();

}  // namespace cyxwiz::servernode::core
