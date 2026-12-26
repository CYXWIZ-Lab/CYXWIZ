#pragma once
// A small CyxCloud gateway on the loopback address, with the rules for private
// and public data that the Cloud Browser relies on. It holds made-up datasets
// in memory; no real service, account or data is used.

#include "datastream.grpc.pb.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cloud_fixture {

namespace pb = cyxcloud::datastream;

inline constexpr int64_t kDay = 24 * 3600;
inline constexpr int64_t kMb = 1024 * 1024;

struct Dataset {
    std::string id, name, owner, description, license, source_path, username;
    std::string verified_by, official_url;
    int64_t bytes = 0;
    int32_t files = 1;
    // Every upload is stored as its owner's, and everybody is told so.
    pb::TrustLevel trust = pb::TRUST_SELF;
    bool is_public = false, removed = false;
    int64_t undo_until = 0;
    std::map<std::string, pb::DatasetShareInfo> shares;  // by the account's id
    std::vector<pb::DatasetFileInfo> paths;
};

class Gateway final : public pb::DataStreamService::Service {
public:
    // Accounts by token: the token names them, "token-ana" or "token-ana-2".
    std::vector<Dataset> datasets;   // change only through With()
    std::atomic<bool> older{false};  // a gateway from before private and public data
    std::atomic<int> calls{0};
    std::atomic<int> cancelled{0};
    int64_t limit = 5 * 1024 * kMb;

    template <typename Change>
    auto With(Change change) {
        std::lock_guard<std::mutex> lock(mutex_);
        return change(*this);
    }
    // The next call of this name waits until Release; the ones after it do not.
    void Hold(const std::string& name) {
        std::lock_guard<std::mutex> lock(mutex_);
        held_ = name;
        waiting_ = false;
    }
    bool Waiting() {
        std::lock_guard<std::mutex> lock(mutex_);
        return waiting_;
    }
    void Release() {
        std::lock_guard<std::mutex> lock(mutex_);
        held_.clear();
        waiting_ = false;
        changed_.notify_all();
    }
    // The next call of this name is refused with these words.
    void Refuse(const std::string& name, grpc::StatusCode code, const std::string& words) {
        std::lock_guard<std::mutex> lock(mutex_);
        refused_ = name;
        refusal_ = {code, words};
    }
    std::string LastToken() {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_token_;
    }
    pb::SetDatasetVisibilityRequest last_publish;
    pb::ShareDatasetRequest last_share;
    std::vector<std::string> reports;
    bool last_verify_full = false;

    grpc::Status ListDatasets(grpc::ServerContext* context, const pb::ListDatasetsRequest* request,
                              pb::ListDatasetsResponse* response) override {
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        // What is listed is what there was when the call came in, however long the answer takes.
        const std::vector<Dataset> then = datasets;
        if (auto status = Enter(context, "ListDatasets", lock, who); !status.ok()) return status;
        int total = 0;
        for (const Dataset& d : then) {
            const bool shared = request->include_shared() && d.shares.count(who) > 0;
            if (d.removed || (d.owner != who && !shared)) continue;
            ++total;
            if (total <= request->offset() || response->datasets_size() >= request->limit()) continue;
            Fill(d, who, *response->add_datasets());
        }
        response->set_total_count(total);
        if (!older) {
            int64_t used = 0;
            for (const Dataset& d : then)
                if (d.owner == who) used += d.bytes;
            response->set_storage_used_bytes(used);
            response->set_storage_limit_bytes(limit);
        }
        return grpc::Status::OK;
    }

    grpc::Status GetDatasetInfo(grpc::ServerContext* context, const pb::GetDatasetInfoRequest* request,
                                pb::DatasetInfoResponse* response) override {
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "GetDatasetInfo", lock, who); !status.ok()) return status;
        const Dataset* d = Find(request->dataset_id());
        if (!d || (d->owner != who && !d->shares.count(who) && !d->is_public)) return NotFound();
        Fill(*d, who, *response->mutable_dataset());
        for (const auto& path : d->paths) *response->add_files() = path;
        return grpc::Status::OK;
    }

    grpc::Status ListPublicDatasets(grpc::ServerContext* context, const pb::ListPublicDatasetsRequest*,
                                    pb::ListPublicDatasetsResponse* response) override {
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "ListPublicDatasets", lock, who); !status.ok()) return status;
        for (const Dataset& d : datasets) {
            if (!d.is_public) continue;
            auto& row = *response->add_datasets();
            row.set_id(d.id);
            row.set_name(d.name);
            row.set_version("1");
            row.set_license(d.license);
            row.set_cached(true);
            row.set_cached_dataset_id(d.id);
            if (!d.verified_by.empty()) row.add_verified_by(d.verified_by);
            row.set_official_url(d.official_url);
            if (older) continue;
            row.set_description(d.description);
            row.set_total_size_bytes(d.bytes);
            row.set_file_count(d.files);
            row.set_published_by(d.username);
        }
        return grpc::Status::OK;
    }

    grpc::Status DeleteDataset(grpc::ServerContext* context, const pb::DeleteDatasetRequest* request,
                               pb::DeleteDatasetResponse* response) override {
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "DeleteDataset", lock, who); !status.ok()) return status;
        Dataset* d = Own(request->dataset_id(), who);
        if (!d) return NotFound();
        response->set_success(true);
        if (d->is_public && d->undo_until <= std::time(nullptr)) {
            d->removed = true;
            response->set_still_public(true);
        } else {
            datasets.erase(datasets.begin() + (d - datasets.data()));
        }
        return grpc::Status::OK;
    }

    grpc::Status VerifyDataset(grpc::ServerContext* context, const pb::VerifyDatasetRequest* request,
                               pb::VerificationResult* response) override {
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "VerifyDataset", lock, who); !status.ok()) return status;
        const Dataset* d = Find(request->dataset_id());
        if (!d) return NotFound();
        last_verify_full = request->full_verification();
        response->set_computed_trust_level(d->trust);
        response->set_dataset_id(request->dataset_id());
        response->set_manifest_valid(true);
        response->set_all_files_valid(true);
        response->set_message("Dataset integrity verified");
        return grpc::Status::OK;
    }

    grpc::Status ShareDataset(grpc::ServerContext* context, const pb::ShareDatasetRequest* request,
                              pb::ShareDatasetResponse* response) override {
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "ShareDataset", lock, who); !status.ok()) return status;
        Dataset* d = Own(request->dataset_id(), who);
        if (!d) return NotFound();
        last_share = *request;
        pb::DatasetShareInfo share;
        share.set_share_id("share-" + request->share_with_user_id());
        share.set_label(request->label());
        *share.mutable_permissions() = request->permissions();
        share.set_created_at(std::time(nullptr));
        d->shares[request->share_with_user_id()] = share;
        response->set_share_id(share.share_id());
        response->set_success(true);
        return grpc::Status::OK;
    }

    grpc::Status SetDatasetVisibility(grpc::ServerContext* context, const pb::SetDatasetVisibilityRequest* request,
                                      pb::SetDatasetVisibilityResponse* response) override {
        if (older) return Service::SetDatasetVisibility(context, request, response);
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "SetDatasetVisibility", lock, who); !status.ok()) return status;
        Dataset* d = Own(request->dataset_id(), who);
        if (!d) return NotFound();
        if (request->make_public()) {
            last_publish = *request;
            if (request->description().empty())
                return {grpc::StatusCode::INVALID_ARGUMENT, "Write a description of 1 to 500 characters."};
            if (request->license().empty()) return {grpc::StatusCode::INVALID_ARGUMENT, "Choose a license."};
            if (!request->rights_confirmed())
                return {grpc::StatusCode::INVALID_ARGUMENT, "Confirm that you have the right to share this data."};
            d->is_public = true;
            d->description = request->description();
            d->license = request->license();
            d->username = who;
            d->undo_until = std::time(nullptr) + kDay;
        } else {
            if (d->undo_until <= std::time(nullptr))
                return {grpc::StatusCode::FAILED_PRECONDITION,
                        "The 24 hours are over: this data stays public. Only CYXWIZ can take it down."};
            d->is_public = false;
            d->undo_until = 0;
        }
        Fill(*d, who, *response->mutable_dataset());
        return grpc::Status::OK;
    }

    grpc::Status ListDatasetShares(grpc::ServerContext* context, const pb::ListDatasetSharesRequest* request,
                                   pb::ListDatasetSharesResponse* response) override {
        if (older) return Service::ListDatasetShares(context, request, response);
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "ListDatasetShares", lock, who); !status.ok()) return status;
        const Dataset* d = Own(request->dataset_id(), who);
        if (!d) return NotFound();
        for (const auto& [account, share] : d->shares) *response->add_shares() = share;
        return grpc::Status::OK;
    }

    grpc::Status RemoveDatasetShare(grpc::ServerContext* context, const pb::RemoveDatasetShareRequest* request,
                                    pb::RemoveDatasetShareResponse* response) override {
        if (older) return Service::RemoveDatasetShare(context, request, response);
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "RemoveDatasetShare", lock, who); !status.ok()) return status;
        Dataset* d = Own(request->dataset_id(), who);
        if (!d) return NotFound();
        const size_t gone = std::erase_if(
            d->shares, [&](const auto& entry) { return entry.second.share_id() == request->share_id(); });
        if (gone == 0) return {grpc::StatusCode::NOT_FOUND, "This share does not exist any more."};
        response->set_success(true);
        return grpc::Status::OK;
    }

    grpc::Status ReportDataset(grpc::ServerContext* context, const pb::ReportDatasetRequest* request,
                               pb::ReportDatasetResponse* response) override {
        if (older) return Service::ReportDataset(context, request, response);
        std::unique_lock<std::mutex> lock(mutex_);
        std::string who;
        if (auto status = Enter(context, "ReportDataset", lock, who); !status.ok()) return status;
        if (!Find(request->dataset_id())) return NotFound();
        reports.push_back(who + ":" + request->dataset_id());
        response->set_success(true);
        return grpc::Status::OK;
    }

private:
    static grpc::Status NotFound() { return {grpc::StatusCode::NOT_FOUND, "This dataset does not exist."}; }

    grpc::Status Enter(grpc::ServerContext* context, const std::string& name, std::unique_lock<std::mutex>& lock,
                       std::string& who) {
        ++calls;
        const auto& metadata = context->client_metadata();
        const auto found = metadata.find("authorization");
        last_token_ = found == metadata.end() ? "" : std::string(found->second.data(), found->second.size());
        const std::string prefix = "Bearer token-";
        if (last_token_.rfind(prefix, 0) != 0) return {grpc::StatusCode::UNAUTHENTICATED, "Sign in first."};
        who = last_token_.substr(prefix.size(), last_token_.find('-', prefix.size()) - prefix.size());
        if (held_ == name) {
            held_.clear();
            waiting_ = true;
            while (waiting_ && !context->IsCancelled())
                changed_.wait_for(lock, std::chrono::milliseconds(5));
            if (context->IsCancelled()) {
                ++cancelled;
                return grpc::Status::CANCELLED;
            }
        }
        if (refused_ == name) {
            refused_.clear();
            return refusal_;
        }
        return grpc::Status::OK;
    }
    Dataset* Find(const std::string& id) {
        const auto it = std::find_if(datasets.begin(), datasets.end(), [&](const Dataset& d) { return d.id == id; });
        return it == datasets.end() ? nullptr : &*it;
    }
    Dataset* Own(const std::string& id, const std::string& who) {
        Dataset* d = Find(id);
        return d && d->owner == who && !d->removed ? d : nullptr;
    }
    void Fill(const Dataset& d, const std::string& who, pb::DatasetInfo& info) const {
        const bool own = d.owner == who;
        info.set_id(d.id);
        info.set_name(d.name);
        info.set_description(d.description);
        info.set_total_size_bytes(d.bytes);
        info.set_file_count(d.files);
        info.set_version(1);
        info.set_created_at(1798113600);
        info.set_trust_level(d.trust);
        if (own || older) info.set_owner_id(d.owner);
        if (older) return;
        info.set_visibility(d.is_public ? "public" : "private");
        info.set_owned(own);
        if (d.is_public) {
            info.set_license(d.license);
            info.set_published_by(d.username);
            if (d.undo_until > std::time(nullptr)) info.set_undo_until(d.undo_until);
        }
        if (own) {
            info.set_share_count(static_cast<int32_t>(d.shares.size()));
            info.set_source_path(d.source_path);
        }
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::string held_, refused_, last_token_;
    grpc::Status refusal_;
    bool waiting_ = false;
};

inline pb::DatasetFileInfo File(const std::string& id, const std::string& path, int64_t bytes) {
    pb::DatasetFileInfo file;
    file.set_id(id);
    file.set_path_in_dataset(path);
    file.set_size_bytes(bytes);
    return file;
}

// What the approved screen shows, for the account "ana".
inline std::vector<Dataset> Examples() {
    std::vector<Dataset> all(6);
    all[0].id = "valves";
    all[0].name = "factory-valves";
    all[0].owner = "ana";
    all[0].bytes = 412 * kMb;
    all[0].paths = {File("f1", "user-5f3a/readme.txt", 9000), File("f2", "user-5f3a/2026/small.parquet", 40),
                    File("f3", "user-5f3a/2026/valves.parquet", 4000)};
    all[1].id = "leaves";
    all[1].name = "leaf-photos";
    all[1].owner = "ana";
    all[1].bytes = 1126 * kMb;
    all[1].files = 3204;
    all[1].paths = {File("f4", "train/leaves.arrow", 1200)};
    pb::DatasetShareInfo share;
    share.set_share_id("share-ben");
    share.set_label("ben@example.com");
    share.add_permissions("read");
    share.add_permissions("stream");
    share.set_created_at(1798113600);
    all[1].shares["ben"] = share;
    all[2].id = "words";
    all[2].name = "short-commands";
    all[2].owner = "ana";
    all[2].username = "ana";
    all[2].description = "One-word voice commands, one second each.";
    all[2].license = "CC BY 4.0";
    all[2].bytes = 268 * kMb;
    all[2].files = 1050;
    all[2].is_public = true;  // for longer than 24 hours
    all[3].id = "pumps";
    all[3].name = "pump-sounds";
    all[3].owner = "ben";
    all[3].bytes = 830 * kMb;
    all[3].files = 620;
    all[3].shares["ana"] = share;
    all[4].id = "bearing";
    all[4].name = "bearing-vibration";
    all[4].verified_by = "CYXWIZ";
    all[4].official_url = "https://example.com/bearings";
    all[4].owner = "cyxwiz";
    all[4].username = "cyxwiz";
    all[4].description = "Readings from a test motor, healthy and worn.";
    all[4].license = "CC BY 4.0";
    all[4].bytes = 640 * kMb;
    all[4].is_public = true;
    all[4].paths = {File("f5", "readings.parquet", 5000)};
    all[5].id = "notes";
    all[5].name = "example-notes";
    all[5].owner = "ana";
    all[5].bytes = 2 * kMb;
    all[5].source_path = "notes/2026";
    return all;
}

struct Server {
    Gateway service;
    std::unique_ptr<grpc::Server> server;
    std::string address;
    Server() {
        service.datasets = Examples();
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&service);
        server = builder.BuildAndStart();
        address = "http://127.0.0.1:" + std::to_string(port);
    }
    ~Server() { Stop(); }
    void Stop() {
        service.Release();
        if (server) server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(1));
        server.reset();
    }
};

}  // namespace cloud_fixture
