#pragma once

#include <string>
#include <memory>
#include <vector>
#include <functional>
#include <atomic>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <grpcpp/grpcpp.h>
#include "datastream.grpc.pb.h"
#include "cloud_dataset_types.h"

namespace network {

// Access token info
struct DataStreamAccessToken {
    std::string token;
    std::string token_id;
    int64_t expires_at = 0;
    std::vector<std::string> scopes;
};

// Streaming batch for training
struct StreamingBatch {
    uint64_t batch_index = 0;
    std::vector<std::vector<uint8_t>> items;
    std::vector<std::vector<uint8_t>> item_hashes;
    std::vector<uint8_t> batch_hash;
    uint64_t total_batches = 0;
    bool is_last = false;
};

// Callbacks for streaming
using BatchCallback = std::function<void(const StreamingBatch& batch)>;
using StreamErrorCallback = std::function<void(const std::string& error)>;
using StreamCompleteCallback = std::function<void(uint64_t total_batches)>;

// Upload progress callback
using UploadProgressCallback = std::function<void(int64_t bytes_sent, int64_t total_bytes)>;

// Ends its owner's calls at once: a panel that closes does not wait for a
// gateway that does not answer. Other owners of the same client are not
// touched. Pass the same one to every call; after Cancel each call fails.
class CallCanceller {
public:
    void Cancel();

private:
    friend class DataStreamClient;
    std::mutex mutex_;
    std::set<grpc::ClientContext*> running_;
    bool cancelled_ = false;
};

/**
 * DataStream client for CyxCloud dataset streaming
 *
 * Provides access to cloud-stored datasets for ML training with:
 * - Dataset browsing and management
 * - Zero-copy batch streaming
 * - Blake3 hash verification
 * - Trust level enforcement
 * - Public dataset integration
 */
class DataStreamClient {
public:
    DataStreamClient();
    ~DataStreamClient();

    // Connection management
    bool Connect(const std::string& gateway_address);
    void Disconnect();
    bool IsConnected() const { return connected_.load(); }
    std::string GetGatewayAddress() const { return gateway_address_; }

    // Authentication
    void SetAuthToken(const std::string& token) {
        std::lock_guard<std::mutex> lock(mutex_);
        auth_token_ = token;
    }
    void ClearAuthToken() { SetAuthToken({}); }
    bool HasAuthToken() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return !auth_token_.empty();
    }

    // ========================================================================
    // Dataset Browsing
    // ========================================================================
    // These calls block: never call them on the GUI thread. Each says how it
    // ended (CloudResult reads as true when it worked).

    // The account's datasets, the newest first, and what the account stores.
    // `limit` 0: all of them from `offset` on (an older gateway: at most 100).
    // `out_total` counts them all.
    CloudResult ListDatasets(std::vector<CloudDatasetInfo>& out_datasets,
                             int limit = 0,
                             int offset = 0,
                             bool include_shared = true,
                             CloudStorage* out_storage = nullptr,
                             int* out_total = nullptr,
                             CallCanceller* canceller = nullptr);

    // Get detailed dataset info
    CloudResult GetDatasetInfo(const std::string& dataset_id,
                               CloudDatasetInfo& out_info,
                               std::vector<CloudFileInfo>& out_files,
                               CallCanceller* canceller = nullptr);

    // The datasets every account can read
    CloudResult ListPublicDatasets(std::vector<PublicDatasetInfo>& out_datasets,
                                   const std::string& name_filter = "",
                                   CallCanceller* canceller = nullptr);

    // ========================================================================
    // Dataset Management
    // ========================================================================

    // Create dataset from uploaded files
    bool CreateDataset(const std::string& name,
                       const std::string& description,
                       const std::vector<std::string>& file_ids,
                       const std::string& schema_json,
                       CloudDatasetInfo& out_dataset);

    // Delete a dataset. `out_still_public`: it left the owner's list, but it
    // was public too long to be taken back, so the data stays.
    CloudResult DeleteDataset(const std::string& dataset_id,
                              bool& out_still_public,
                              CallCanceller* canceller = nullptr);

    // Make a dataset public (needs all three answers), and private again
    // within 24 hours. The answer is the dataset as it is now.
    CloudResult PublishDataset(const std::string& dataset_id,
                               const std::string& description,
                               const std::string& license,
                               bool rights_confirmed,
                               CloudDatasetInfo& out_dataset,
                               CallCanceller* canceller = nullptr);
    CloudResult UnpublishDataset(const std::string& dataset_id,
                                 CloudDatasetInfo& out_dataset,
                                 CallCanceller* canceller = nullptr);

    // Share with one account. `label` is what the owner typed (an email);
    // only the owner gets it back.
    CloudResult ShareDataset(const std::string& dataset_id,
                             const std::string& share_with_user_id,
                             const std::vector<std::string>& permissions,
                             const std::string& label,
                             CallCanceller* canceller = nullptr);
    CloudResult ListDatasetShares(const std::string& dataset_id,
                                  std::vector<DatasetShare>& out_shares,
                                  CallCanceller* canceller = nullptr);
    CloudResult RemoveDatasetShare(const std::string& dataset_id,
                                   const std::string& share_id,
                                   CallCanceller* canceller = nullptr);

    // Tell CYXWIZ about a public dataset that should not be there.
    CloudResult ReportDataset(const std::string& dataset_id,
                              const std::string& reason,
                              CallCanceller* canceller = nullptr);

    // ========================================================================
    // File Upload
    // ========================================================================

    // Upload a file to CyxCloud
    bool UploadFile(const std::string& filepath,
                    std::string& out_file_id,
                    UploadProgressCallback progress_callback = nullptr);

    // Upload data from memory
    bool UploadFileData(const std::string& filename,
                        const std::vector<uint8_t>& data,
                        const std::string& content_type,
                        std::string& out_file_id,
                        UploadProgressCallback progress_callback = nullptr);

    // ========================================================================
    // Verification
    // ========================================================================

    // Verify dataset integrity
    CloudResult VerifyDataset(const std::string& dataset_id,
                              DatasetVerificationResult& out_result,
                              bool check_public_registry = true,
                              bool full_verification = false,
                              CallCanceller* canceller = nullptr);

    // ========================================================================
    // Access Tokens
    // ========================================================================

    // Create access token for node streaming
    bool CreateAccessToken(const std::string& dataset_id,
                           DataStreamAccessToken& out_token,
                           const std::string& node_id = "",
                           int64_t ttl_seconds = 86400);

    // Revoke an access token
    bool RevokeAccessToken(const std::string& token_id);

    // ========================================================================
    // Batch Streaming
    // ========================================================================

    // Start streaming batches (non-blocking). Explicit cancellation suppresses
    // both the success callback and the RPC error callback.
    bool StartStreaming(const std::string& dataset_id,
                        int32_t batch_size,
                        BatchCallback on_batch,
                        StreamErrorCallback on_error = nullptr,
                        StreamCompleteCallback on_complete = nullptr,
                        int64_t start_index = 0,
                        int32_t prefetch_batches = 4,
                        TrustLevel max_trust_level = TrustLevel::Verified,
                        bool shuffle = true,
                        int64_t seed = 0,
                        const std::string& access_token = "");

    // A worker callback can request cancellation. The owner joins on stop,
    // restart or disconnect and must retain the client until then.
    void StopStreaming();

    // Check if streaming is active
    bool IsStreaming() const { return streaming_.load(); }

    // Get streaming progress (0.0 - 1.0)
    float GetStreamingProgress() const;

    // Get total batches (available after first batch received)
    uint64_t GetTotalBatches() const { return total_batches_.load(); }

    // ========================================================================
    // Error Handling
    // ========================================================================

    std::string GetLastError() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_error_;
    }

private:
    friend struct NetworkWorkerTestAccess;
    using Stub = cyxcloud::datastream::DataStreamService::Stub;
    // How long a call may take before it counts as unanswered, and whether it
    // changes something in CyxCloud.
    struct Limit {
        int seconds;
        bool change;
    };
    static constexpr Limit kList{20, false};
    static constexpr Limit kChange{60, true};
    static constexpr Limit kDelete{120, true};   // erases the data on every storage computer
    static constexpr Limit kVerify{300, false};  // looks at every file
    static constexpr Limit kReport{60, false};   // sending it twice does no harm
    // Helper to add auth metadata
    void AddAuthMetadata(grpc::ClientContext& context);
    // Fills `owned` when an older gateway sent these datasets: it does not say it.
    CloudResult FindOwned(std::span<CloudDatasetInfo> datasets, CallCanceller* canceller);
    void SetLastError(std::string text);
    // One unary call: the sign-in, a time limit and the canceller, then how it
    // ended. `name` is for GetLastError and the log.
    template <typename Request, typename Response>
    CloudResult Call(const char* name, Limit limit,
                     grpc::Status (Stub::*method)(grpc::ClientContext*, const Request&, Response*),
                     const Request& request, Response& response, CallCanceller* canceller);

    // Convert proto types to local types
    static CloudDatasetInfo ConvertDatasetInfo(const cyxcloud::datastream::DatasetInfo& proto);
    static CloudFileInfo ConvertFileInfo(const cyxcloud::datastream::DatasetFileInfo& proto);
    static PublicDatasetInfo ConvertPublicDatasetInfo(const cyxcloud::datastream::PublicDatasetInfo& proto);
    static TrustLevel ConvertTrustLevel(cyxcloud::datastream::TrustLevel proto);

    // Streaming thread function
    void StreamingThread(const std::string& dataset_id,
                         int32_t batch_size,
                         BatchCallback on_batch,
                         StreamErrorCallback on_error,
                         StreamCompleteCallback on_complete,
                         int64_t start_index,
                         int32_t prefetch_batches,
                         TrustLevel max_trust_level,
                         bool shuffle,
                         int64_t seed,
                         const std::string& access_token);

    std::atomic<bool> connected_{false};
    std::string gateway_address_;
    mutable std::mutex mutex_;  // auth_token_, last_error_ and the stub's pointer
    std::string auth_token_;
    std::string last_error_;

    std::shared_ptr<grpc::Channel> channel_;
    // Shared, so that a call on another thread outlives a Disconnect.
    std::shared_ptr<Stub> stub_;

    // Streaming state
    std::atomic<bool> streaming_{false};
    std::atomic<bool> should_stop_{false};
    std::atomic<uint64_t> current_batch_{0};
    std::atomic<uint64_t> total_batches_{0};
    std::thread streaming_thread_;
    std::unique_ptr<grpc::ClientContext> stream_context_;
};

} // namespace network
