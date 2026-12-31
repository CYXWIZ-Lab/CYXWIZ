// daemon_client.h - how the terminal interface asks the daemon
#pragma once

#include "core/node_jobs.h"
#include "core/node_status.h"

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::servernode::ipc {

// Shares, 0 to 1, and the memory of the first card
struct SystemMetrics {
    float cpu_usage = 0.0f;
    float gpu_usage = 0.0f;
    float ram_usage = 0.0f;
    float vram_usage = 0.0f;
    uint64_t vram_total = 0;
    uint64_t vram_used = 0;
};

struct DaemonStatus {
    std::string node_id;
    bool connected_to_central = false;  // it answered last time
    std::string central_server;         // the address the node uses
    SystemMetrics metrics;
    std::string gpu_name;
    int gpu_count = 0;
    core::NodeStatus node;  // how the node is doing, in words; no title: it did not say
};

struct LogEntry {
    int64_t timestamp = 0;
    std::string level;
    std::string message;
    uint64_t number = 0;  // counts up while the node runs
};

class DaemonClient {
public:
    DaemonClient();
    ~DaemonClient();

    bool Connect(const std::string& address);
    void Disconnect();
    bool IsConnected() const { return connected_.load(); }
    std::string GetAddress() const { return address_; }
    void SetTargetAddress(const std::string& address) { address_ = address; }

    bool GetStatus(DaemonStatus& status);
    bool ListJobs(std::vector<core::NodeJob>& jobs);  // those that have not ended
    bool CancelJob(const std::string& job_id, std::string& error);
    bool GetLogs(std::vector<LogEntry>& entries, int limit);

private:
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<class DaemonServiceStub> stub_;
    std::string address_;
    std::atomic<bool> connected_{false};

    // Brings the connection back: a call that finds the daemon unreachable
    // marks the client disconnected, and while it is, this thread waits on the
    // same channel and marks it connected again once the daemon answers (a
    // restarted daemon, or one started after this program). The channel and stub
    // are kept, so no call can use a stub that was freed.
    void StartWatch();
    void StopWatch();
    std::thread watch_thread_;
    std::atomic<bool> watch_stop_{false};
};

} // namespace cyxwiz::servernode::ipc
