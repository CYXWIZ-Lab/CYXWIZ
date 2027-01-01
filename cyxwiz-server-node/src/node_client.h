#pragma once

#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <grpcpp/grpcpp.h>
#include "node.pb.h"
#include "node.grpc.pb.h"
#include "common.pb.h"
#include "reservation.pb.h"
#include "reservation.grpc.pb.h"
#include "core/node_memory.h"
#include "core/node_status.h"

namespace cyxwiz {
namespace servernode {

// Device allocation information from GUI
// Used to specify which devices the user wants to share and their resource limits
struct DeviceAllocation {
    int device_type;           // 0=CPU, 1=CUDA, 2=OpenCL, 3=Metal (core/lent_devices.h)
    int device_id;             // Device index (0, 1, 2, etc.)
    std::string device_name;   // Human-readable name (e.g., "NVIDIA RTX 3080")
    bool is_enabled;           // Whether user enabled this device for sharing
    uint64_t vram_total_mb;    // Total VRAM in MB (GPU only)
    uint64_t vram_allocated_mb; // VRAM allocated for sharing in MB
    int cores_allocated;       // CPU cores allocated (CPU only)
    uint64_t memory_total;     // Total memory in bytes
    int compute_units;         // Compute units (GPU cores)
    bool operator==(const DeviceAllocation&) const = default;
};

// Hardware information collector
class HardwareDetector {
public:
    static protocol::NodeInfo DetectHardwareInfo(const std::string& node_id);
    // Verified routes, their training benchmarks, environment fingerprint and
    // compute_score (TOFIX118 P3).
    static void FillMeasuredCapability(protocol::NodeInfo* node_info);
    static int64_t GetAvailableRAM();  // Public - needed for heartbeat updates
    static int64_t GetTotalRAM();
    // The IPv4 addresses that others can know this machine by; none without a network
    static std::vector<std::string> GetLocalAddresses();

private:
    static int GetCPUCores();
    static void DetectDevices(protocol::NodeInfo* node_info);
};

// gRPC client for communicating with Central Server
class NodeClient {
public:
    NodeClient(const std::string& central_server_address, const std::string& node_id);

    // Where to renew the sign-in token
    void SetAuthApiUrl(const std::string& url) { if (!url.empty()) auth_api_url_ = url; }
    const std::string& AuthApiUrl() const { return auth_api_url_; }
    ~NodeClient();

    // Where the machine's addresses come from; a test gives others.
    void SetLocalAddresses(std::function<std::vector<std::string>()> addresses) { local_addresses_ = std::move(addresses); }

    // Hears what Engines' tickets are checked with, each time the server says something else. Set it
    // before RememberIn, which knows what the server said last.
    void OnTicketKeys(std::function<void(const std::vector<std::string>&)> hear) { on_ticket_keys_ = std::move(hear); }

    // The file with what this node remembers. It takes its id and its sign-in
    // from there, and keeps them there from now on.
    void RememberIn(core::NodeMemoryFile& memory);

    // The owner lends these devices, until Disconnect(). The thread of
    // StartHeartbeat registers the node, and again when the central server has
    // lost it. Nothing happens when they are the ones it knows.
    void OfferDevices(const std::vector<DeviceAllocation>& allocations);
    // OfferDevices, and registers now, for an owner who waits for the answer.
    // refusal: the server's own words when it answered and said no; else unchanged.
    // Renew the sign-in first: here it is only looked at, as callers hold locks.
    bool TakePart(const std::vector<DeviceAllocation>& allocations, std::string* refusal = nullptr);
    // The owner lends: also while the server is away or refuses the node
    bool TakesPart() const { return takes_part_; }

    // The thread that keeps the node online and its sign-in fresh
    void StartHeartbeat(int interval_seconds = 10);
    void StopHeartbeat();

    // The owner lends nothing any more. The sign-in stays.
    void Disconnect();
    // Disconnect, and forget the sign-in. False: the file with it cannot be
    // written now; that is tried on.
    bool SignOut();

    // Send single heartbeat. `leaving`: the last one; the central server offers
    // this node to nobody from then on.
    bool SendHeartbeat(bool leaving = false);
    // Whether the node takes new jobs has changed: tell the central server now
    void BeatNow();
    // Asks it now and waits until that round is over, at most `limit`: Link()
    // says what it gave
    void AskNow(std::chrono::seconds limit);
    // Others can get this machine now: the central server knows it, and offers it
    bool OffersJobs() const;

    // Update active jobs list
    void SetActiveJobs(const std::vector<std::string>& job_ids);

    // Get assigned node ID from server
    // The Central Server's id once registered (it replaces the local id);
    // read from other threads, e.g. the P2P service (TOFIX118 gap 3).
    std::string GetNodeId() const {
        std::lock_guard<std::mutex> lock(node_id_mutex_);
        return node_id_;
    }

    const std::string& ServerAddress() const { return central_server_address_; }

    // The central server has given this node its id since the start
    bool IsRegistered() const { return is_registered_; }

    // What the central server last said, or that it did not answer. A node
    // that registered once is not connected while the server is away.
    core::ServerLink Link() const {
        std::lock_guard<std::mutex> lock(link_mutex_);
        return link_;
    }

    // The end of the reservation the central server named last (Unix time); 0:
    // nobody has this machine. A job's own sign-in can know a later one.
    std::int64_t ReservedUntil() const { return reserved_until_; }

    // The owner's sign-in token (JWT). The thread renews it at the accounts
    // service, because the central server refuses expired tokens.
    void SetAuthToken(const std::string& token);
    // The owner signed in. A node that takes part goes on under the new sign-in
    // at once. When it belongs to another account, a node in service stays with
    // its own; else the node leaves its old account, and what that one wished:
    // the new owner offers it anew.
    // False: the node kept the account it has.
    // `machine`: its place in the account and its key, when the sign-in brought
    // them along; that ended the key before it.
    struct MachineKey {
        std::string id, key;
    };
    bool SignIn(const std::string& token, const MachineKey& machine = {});
    // It works for an account, and stays with it when another one signs in
    bool KeepsItsAccount() const;
    // `token` was exchanged for `renewed`; not when the owner signed in meanwhile
    void SignInRenewed(const std::string& token, const std::string& renewed);
    // The accounts service ended the sign-in `token`: the machine was removed
    // from the account, or the account is no longer good. The node signs out,
    // and keeps the service's words for its owner. The wish to take part stays:
    // the next sign-in of this account brings it back.
    void SignInEnded(const std::string& token, const std::string& reason);
    // The sign-in was refused or ran out: the node is offline until the owner
    // signs in again.
    bool NeedsSignIn() const {
        std::lock_guard<std::mutex> lock(token_mutex_);
        return needs_sign_in_;
    }
    bool HasAuthToken() const { return !CurrentToken().empty(); }
    std::string CurrentToken() const {
        std::lock_guard<std::mutex> lock(token_mutex_);
        return auth_token_;
    }
    // Renews it in the second half of its life, with this machine's key when it
    // has one: that also renews a sign-in that ran out. True when it is usable
    // afterwards.
    bool RefreshAuthTokenIfDue();

    // ========================================================================
    // Job Status Reporting (Server Node → Central Server)
    // ========================================================================

    // Update job progress during training
    bool UpdateJobStatus(
        const std::string& job_id,
        protocol::StatusCode status,
        double progress,                              // 0.0 to 1.0
        const std::map<std::string, double>& metrics, // loss, accuracy, etc.
        int32_t current_epoch,
        const std::string& log_message = ""
    );

    // Report final job result (completion or failure)
    bool ReportJobResult(
        const std::string& job_id,
        protocol::StatusCode final_status,            // STATUS_SUCCESS or STATUS_FAILED
        const std::map<std::string, double>& final_metrics,
        const std::string& model_weights_uri = "",
        const std::string& model_weights_hash = "",
        int64_t model_size = 0,
        int64_t total_compute_time_ms = 0,
        const std::string& error_message = "",
        const protocol::JobTiming* timing = nullptr,                 // TOFIX118 P3
        const protocol::EnvironmentFingerprint* environment = nullptr
    );

    // ========================================================================
    // Reservation-Based Payment System (Server Node → Central Server)
    // ========================================================================

    // A job of a reservation ended (it counts for this node's score), or the
    // reservation itself did (which releases its payment). The report goes out as
    // soon as the central server answers this node, in the order they came; nobody
    // waits for it here. While the server is away it is kept, until a day after the
    // reservation's end (`reservation_ends`, Unix time): the server has forgotten it
    // then. It is sent once at most, as the server counts every one that it gets.
    // Kept in memory only.
    void ReportJobEnd(protocol::ReportJobCompleteFromNodeRequest report, std::int64_t reservation_ends);
    void ReportReservationEnd(protocol::ReportReservationEndFromNodeRequest report, std::int64_t reservation_ends);

private:
    void HeartbeatLoop();
    // With round_mutex_ held:
    bool Register(std::string* refusal);
    bool Report();  // registers when that is due, then a heartbeat
    bool HasMoved() const;  // the machine left the address the central server knows
    void SayGoodbye();
    // In the memory file; with no lock held:
    // Id and sign-in. `signed_in`: anew, with this key; without one the machine
    // gets a new one, as its own can be from before a change of the password
    void Keep(const MachineKey* signed_in = nullptr);
    void Wish(bool takes_part);  // what the owner said, and only then: a node that cannot lend now still has the wish
    void TakeToken(const std::string& token);  // with token_mutex_ held
    void AddAuthMetadata(grpc::ClientContext& context);
    void SignInRefused(const std::string& token, const std::string& reason);
    // A refused sign-in stays the node's state until there is a new one: a
    // server that goes away meanwhile does not hide it.
    void SetLink(core::ServerLink::State state, const std::string& reason = {}, bool too_old = false);
    struct EndReport {
        std::variant<protocol::ReportJobCompleteFromNodeRequest, protocol::ReportReservationEndFromNodeRequest> request;
        std::int64_t until = 0;  // Unix time
    };
    void KeepReport(EndReport report);
    void ReportLoop();
    bool Send(EndReport report, grpc::ClientContext& context);  // false: it did not reach the server
    void StoreLink(core::ServerLink::State state, const std::string& reason = {}, bool too_old = false);  // with token_mutex_ held

    std::string central_server_address_;
    // Where the sign-in is renewed (the daemon's yaml or --server). It was
    // read from a BackendManager config the daemon never loads, so renewal
    // always went to the built-in 127.0.0.1:3002 (TOFIX168).
    std::string auth_api_url_ = "http://127.0.0.1:3002/api";
    std::string node_id_;
    mutable std::mutex node_id_mutex_;  // guards node_id_ writes vs GetNodeId
    std::string session_token_;
    std::string auth_token_;  // JWT token for authentication (token_mutex_)
    bool needs_sign_in_ = false;  // the sign-in was refused, ended or ran out (token_mutex_)
    long long refresh_after_ = 0;  // the last renewal failed: not before this time (token_mutex_)
    mutable std::mutex token_mutex_;
    std::atomic<bool> is_registered_;
    std::atomic<std::int64_t> reserved_until_{0};

    // One talk with the central server at a time: a heartbeat, a registration,
    // or the end of both. Taken first.
    std::mutex round_mutex_;
    std::vector<DeviceAllocation> devices_;  // round_mutex_
    std::atomic<bool> takes_part_{false};
    std::atomic<bool> must_register_{false};  // the server does not know the node, or not its devices or address of now
    std::string registered_address_;  // round_mutex_
    void HearTicketKeys(std::vector<std::string> keys);
    std::function<void(const std::vector<std::string>&)> on_ticket_keys_;
    std::mutex ticket_keys_mutex_;  // also held while on_ticket_keys_ hears them
    std::optional<std::vector<std::string>> ticket_keys_;  // none: not heard yet

    std::function<std::vector<std::string>()> local_addresses_ = &HardwareDetector::GetLocalAddresses;

    core::NodeMemoryFile* memory_ = nullptr;

    std::unique_ptr<protocol::NodeService::Stub> stub_;
    std::unique_ptr<protocol::JobStatusService::Stub> job_status_stub_;
    std::unique_ptr<protocol::JobReservationService::Stub> reservation_stub_;
    std::shared_ptr<grpc::Channel> channel_;

    // Heartbeat thread
    std::thread heartbeat_thread_;
    std::mutex heartbeat_mutex_;  // starting and stopping heartbeat_thread_
    std::atomic<bool> should_stop_heartbeat_{false};
    // The next heartbeat goes out now: the owner signed in, or the node ends
    std::condition_variable heartbeat_due_;
    std::mutex heartbeat_due_mutex_;
    bool heartbeat_due_now_ = false;  // heartbeat_due_mutex_
    std::uint64_t rounds_begun_ = 0, rounds_done_ = 0;  // of the heartbeat; heartbeat_due_mutex_

    // Has its own thread: a slow answer must not hold up the heartbeats
    std::thread report_thread_;
    std::mutex reports_mutex_;  // for these
    std::condition_variable reports_due_;
    std::deque<EndReport> reports_;
    bool server_answered_ = false;  // a heartbeat, since the last report came
    bool reports_over_ = false;
    grpc::ClientContext* sending_ = nullptr;

    core::ServerLink link_;  // link_mutex_, taken last
    mutable std::mutex link_mutex_;
    int heartbeat_interval_seconds_;

    // Current status
    std::vector<std::string> active_jobs_;
    std::mutex jobs_mutex_;
};

} // namespace servernode
} // namespace cyxwiz
