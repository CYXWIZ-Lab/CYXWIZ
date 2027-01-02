// daemon_service.h - gRPC service for daemon management (IPC)
#pragma once

#include "core/machine_capability.h"
#include "core/node_options.h"
#include "core/node_status.h"
#include "core/own_work.h"
#include "core/start_with_computer.h"

#include <grpcpp/grpcpp.h>
#include <daemon.grpc.pb.h>
#include <memory>
#include <string>
#include <atomic>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <vector>
#include <functional>

namespace cyxwiz::servernode {

class DeviceCheck;
class JobExecutor;
class DeploymentManager;
class MachineAccount;
class NodeClient;
struct DeviceAllocation;

namespace core {
    struct ChosenDevice;
    class NodeMemoryFile;
    class MetricsCollector;
    class ConfigManager;
}

namespace ipc {

// Ends the daemon, and with `again` starts it anew
using EndDaemon = std::function<void(bool again)>;
// Stops a job for the node's owner; false: there is no such job
using StopJob = std::function<bool(const std::string& job_id)>;
// Opens the services for the models and loads those served before, or closes them.
// `anew`: those are forgotten. Returns what failed; empty: done.
using ServeModels = std::function<std::string(bool on, bool anew)>;
// When the last running reservation ends (Unix time); 0: none runs. With `wait`
// also one that gets in this moment; without, the answer never waits.
using ReservedUntil = std::function<std::int64_t(bool wait)>;

class DaemonServiceImpl final : public cyxwiz::daemon::DaemonService::Service {
public:
    DaemonServiceImpl(
        const std::string& node_id,
        StopJob stop_job,
        ReservedUntil reserved_until,
        DeploymentManager* deployment_manager,
        NodeClient* node_client,
        core::NodeMemoryFile& memory,
        core::MetricsCollector* metrics,
        core::ConfigManager* config
    );

    ~DaemonServiceImpl();

    void SetEndDaemon(EndDaemon end);
    // Before Start: for a start with the computer, which repeats it
    void SetStarted(core::NodeStart start) {
        start_ = std::move(start);
        options_ = core::OptionsOf(start_.arguments);
    }
    // Before Start. Without one the devices cannot be checked from here.
    void SetDeviceCheck(DeviceCheck& check) { device_check_ = &check; }
    // Before Start. `address`: where programs ask the models; `only_this_machine`: no
    // other computer reaches it.
    void SetServeModels(ServeModels serve, std::string address, bool only_this_machine) {
        serve_models_ = std::move(serve);
        models_address_ = std::move(address);
        models_for_this_machine_ = only_this_machine;
    }
    // Models for the owner's own programs, from now on or no more. What failed is also in
    // the log and in the node's state: it goes on without them.
    std::string Serve(bool on, bool anew = false);
    // Whether the node shows its icon now
    void SetHasIcon(bool has_icon) { has_icon_ = has_icon; }
    // The owner's choice, for every way to it. Returns why not; empty: done.
    std::string GoOffline(bool offline);
    // Before Start: whether the owner's account lists this machine
    void SetMachineAccount(MachineAccount& account) { machine_account_ = &account; }

    // The node ends: a change now would not be kept, or would bring it back into
    // the server's list. Everything else is answered until Stop.
    void NodeEnds() { ending_ = true; }

    // Whether the owner's own programs keep the card busy that jobs train on: every ten seconds
    // from Start on, in the thread that measures. Changes what the central server offers.
    void SeeOwnWork();
    // The same, seen by somebody else. `card`: as Windows counts it, empty: none is lent;
    // `use`: empty: the counters did not answer; `program`: that uses the most, empty: not known
    void SeeOwnWork(const std::string& card, const std::optional<core::CardUse>& use, const std::string& program, std::int64_t now);

    // How the node is doing now
    core::NodeStatus Status() const;
    // This computer slept until now, and nobody could reserve it
    void WasAsleep() { not_free_until_ = static_cast<std::int64_t>(std::time(nullptr)); }

    // The devices this machine has, not chosen yet
    std::vector<core::ChosenDevice> FindDevices() const;

    // Finds out which paths train closed in, while no job can come: with `all` each that passed its
    // check, else those that jobs would take and nobody has tried. Then it lends as before with what
    // that changes (GoOn). `try_path`: as JobExecutor::TryPath.
    using TryPath = std::function<std::optional<std::string>(const cyxwiz::RouteQualificationRecord& path)>;
    void TryPaths(bool all, const TryPath& try_path);
    // Every few seconds: starts that on the thread of the device check, once nobody has the machine.
    // When it is not known after it, again in ten minutes, and then less and less often. `refused`: on
    // this path a closed-in job could not begin, so what was tried before says nothing any more.
    void TryPathsWhenDue(const std::optional<cyxwiz::ProcessDeviceSelection>& refused = {},
                         std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

    // After a start and before any port opens, so that no job gets in on another
    // device: lends what was lent before, and offers it when the node took part
    // then. NodeClient::StartHeartbeat brings it online. Also after a check of the
    // devices, which can change what passes and what is fastest, and after a change of
    // what models take of the memory.
    void GoOn();

    // Start the gRPC server
    bool Start(const std::string& address);
    void Stop();
    bool IsRunning() const { return running_.load(); }

    // gRPC Service Methods - Status
    grpc::Status GetStatus(grpc::ServerContext* context,
        const cyxwiz::daemon::GetStatusRequest* request,
        cyxwiz::daemon::GetStatusResponse* response) override;

    // Jobs
    grpc::Status ListJobs(grpc::ServerContext* context,
        const cyxwiz::daemon::ListJobsRequest* request,
        cyxwiz::daemon::ListJobsResponse* response) override;

    grpc::Status CancelJob(grpc::ServerContext* context,
        const cyxwiz::daemon::CancelJobRequest* request,
        cyxwiz::daemon::CancelJobResponse* response) override;

    // Models
    grpc::Status ListModels(grpc::ServerContext* context,
        const cyxwiz::daemon::ListModelsRequest* request,
        cyxwiz::daemon::ListModelsResponse* response) override;

    grpc::Status StopModel(grpc::ServerContext* context,
        const cyxwiz::daemon::StopModelRequest* request,
        cyxwiz::daemon::StopModelResponse* response) override;

    grpc::Status TryModelAgain(grpc::ServerContext* context,
        const cyxwiz::daemon::TryModelAgainRequest* request,
        cyxwiz::daemon::TryModelAgainResponse* response) override;

    // Configuration
    grpc::Status GetConfig(grpc::ServerContext* context,
        const cyxwiz::daemon::GetConfigRequest* request,
        cyxwiz::daemon::GetConfigResponse* response) override;

    grpc::Status SetConfig(grpc::ServerContext* context,
        const cyxwiz::daemon::SetConfigRequest* request,
        cyxwiz::daemon::SetConfigResponse* response) override;

    // Logs
    grpc::Status GetLogs(grpc::ServerContext* context,
        const cyxwiz::daemon::GetLogsRequest* request,
        cyxwiz::daemon::GetLogsResponse* response) override;

    grpc::Status StreamLogs(grpc::ServerContext* context,
        const cyxwiz::daemon::StreamLogsRequest* request,
        grpc::ServerWriter<cyxwiz::daemon::LogEntry>* writer) override;

    // Daemon Control
    grpc::Status Shutdown(grpc::ServerContext* context,
        const cyxwiz::daemon::ShutdownRequest* request,
        cyxwiz::daemon::ShutdownResponse* response) override;

    grpc::Status Restart(grpc::ServerContext* context,
        const cyxwiz::daemon::RestartRequest* request,
        cyxwiz::daemon::RestartResponse* response) override;

    // Resource Allocation & Central Server Connection
    grpc::Status SignIn(grpc::ServerContext* context,
        const daemon::SignInRequest* request,
        daemon::SignInResponse* response) override;

    grpc::Status SignInWithCode(grpc::ServerContext* context,
        const daemon::SignInWithCodeRequest* request,
        grpc::ServerWriter<daemon::SignInWithCodeUpdate>* writer) override;

    grpc::Status SignOut(grpc::ServerContext* context,
        const daemon::SignOutRequest* request,
        daemon::SignOutResponse* response) override;

    grpc::Status GetDevices(grpc::ServerContext* context,
        const daemon::GetDevicesRequest* request,
        daemon::GetDevicesResponse* response) override;

    grpc::Status CheckDevices(grpc::ServerContext* context,
        const daemon::CheckDevicesRequest* request,
        daemon::CheckDevicesResponse* response) override;

    grpc::Status SetOffline(grpc::ServerContext* context,
        const daemon::SetOfflineRequest* request,
        daemon::SetOfflineResponse* response) override;

    grpc::Status AskServer(grpc::ServerContext* context,
        const daemon::AskServerRequest* request,
        daemon::AskServerResponse* response) override;

    grpc::Status SetAllocations(grpc::ServerContext* context,
        const cyxwiz::daemon::SetAllocationsRequest* request,
        cyxwiz::daemon::SetAllocationsResponse* response) override;

    grpc::Status DisconnectFromCentral(grpc::ServerContext* context,
        const cyxwiz::daemon::DisconnectFromCentralRequest* request,
        cyxwiz::daemon::DisconnectFromCentralResponse* response) override;

private:
    // Jobs train on these devices from here on; in_service: as the central server
    // hears of them. Returns why they cannot be lent; then nothing has changed.
    // `next_step`: what the owner can do about a problem. `as_before`: what does not work closed in
    // any more is left out, and the rest goes on. In `chosen` the owner's word for jobs that are not
    // closed in goes where nothing needs it any more.
    std::string Lend(std::vector<core::ChosenDevice>& chosen, std::vector<DeviceAllocation>& in_service,
                     std::string* next_step = nullptr, bool as_before = false);
    // A path that jobs take and nobody has tried closed in. `next_job`: only the one that the next job takes
    std::optional<cyxwiz::RouteQualificationRecord> PathToTry(bool next_job = false);
    // Who keeps the devices from being checked now, in a sentence; empty: nobody. It counts only with
    // new jobs already kept out. `also_reserved`: a reservation without a job does not. `wait`: for a
    // job that is just coming in
    std::string WhoHasIt(bool also_reserved, bool wait = true) const;

    // What this machine can do. Kept until GoOn, which follows each check of the devices,
    // or until they are measured anew: the window asks for it every few seconds.
    std::shared_ptr<const cyxwiz::MachineCapability> Capability();
    // The card that jobs train on, as the counters of Windows call it; empty: none, or not known
    std::string LentCard() const;
    // Offline or not, as the node remembers it: after a start, and after what makes it
    // leave the server, which ends that choice
    void OfflineAsRemembered();

    std::string node_id_;
    StopJob stop_job_;
    ReservedUntil reserved_until_;
    // By a job's own sign-in, or as the central server says: it knows it before the first job
    std::int64_t HeldUntil(bool wait) const;
    DeploymentManager* deployment_manager_;
    NodeClient* node_client_;
    core::NodeMemoryFile& memory_;
    core::MetricsCollector* metrics_;
    core::ConfigManager* config_;
    core::NodeStart start_;
    core::NodeOptions options_;  // of these, those that decide over the settings
    mutable std::atomic<std::int64_t> not_free_until_{0};  // seconds since 1970; the main loop asks every few seconds
    DeviceCheck* device_check_ = nullptr;
    // Of TryPathsWhenDue, which one thread calls
    std::chrono::steady_clock::time_point next_try_;
    std::chrono::minutes try_wait_{0};
    bool job_was_refused_ = false;
    MachineAccount* machine_account_ = nullptr;
    ServeModels serve_models_;
    std::string models_address_;
    bool models_for_this_machine_ = true;
    std::mutex serve_mutex_;  // closing waits for the requests that the models still answer
    mutable std::mutex models_problem_mutex_;
    std::string models_problem_;  // why they are not served though they should be
    std::atomic<bool> ending_{false};

    core::CardCounters card_counters_;  // these two are of the thread that looks
    std::pair<std::uint32_t, std::string> busiest_;  // a process and what it is called
    std::atomic<bool> sees_own_use_{core::CardCounters::Known()};
    mutable std::mutex own_work_mutex_;
    core::OwnWork own_work_;
    std::string own_program_, lent_card_;

    std::unique_ptr<grpc::Server> server_;
    std::atomic<bool> running_{false};
    const std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();

    EndDaemon end_daemon_;
    std::atomic<bool> has_icon_{false};
    std::mutex callback_mutex_;

    // One at a time: signing in, registering and leaving the central server. Whoever has
    // it can wait for that server for some seconds.
    std::mutex account_mutex_;
    std::mutex capability_mutex_;
    std::shared_ptr<const cyxwiz::MachineCapability> capability_;
    std::filesystem::file_time_type measured_;  // the file with the speeds in it
    // Grows with every sign-in, sign-out and new code: only the newest code signs in
    std::atomic<std::uint64_t> account_changes_{0};
};

} // namespace ipc
} // namespace cyxwiz::servernode
